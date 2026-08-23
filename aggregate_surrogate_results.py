"""Aggregate replicate surrogate runs into paper-ready tables and figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from surrogate_common import LABEL_STAGES, load_json, sha256


AUDIT_COLUMNS = (
    "layers",
    "label",
    "seed",
    "test_rmse_vs_training_label",
    "test_rmse_vs_corrected_target",
    "label_definition_rmse_vs_corrected_target",
    "surrogate_mse",
    "label_definition_mse",
    "cross_term",
    "total_corrected_mse",
    "mse_closure_residual",
    "integrated_rmse_vs_corrected_target",
    "last_layer_model_change_rmse",
    "last_layer_training_physics_change_rmse",
    "last_layer_corrected_physics_change_rmse",
    "last_layer_permutation_delta_mse_vs_training_label",
    "best_epoch",
    "controlled_protocol_sha256",
    "design_sha256",
    "split_sha256",
    "corrected_target_sha256",
    "selected_split_index_content_sha256",
    "metrics_path",
)


def _nested(record: dict[str, object], *keys: str) -> object:
    value: object = record
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"metrics file is missing {'.'.join(keys)}")
        value = value[key]
    return value


def _audit_row(record: dict[str, object], path: Path) -> dict[str, object]:
    if record.get("status") != "complete":
        raise ValueError(f"incomplete run: {path}")
    return {
        "layers": int(record["layers"]),
        "label": str(record["label"]),
        "seed": int(record["seed"]),
        "test_rmse_vs_training_label": float(record["test_rmse_vs_training_label"]),
        "test_rmse_vs_corrected_target": float(record["test_rmse_vs_corrected_target"]),
        "label_definition_rmse_vs_corrected_target": float(
            record["label_definition_rmse_vs_corrected_target"]
        ),
        "surrogate_mse": float(_nested(record, "mse_decomposition", "surrogate_mse")),
        "label_definition_mse": float(
            _nested(record, "mse_decomposition", "label_definition_mse")
        ),
        "cross_term": float(_nested(record, "mse_decomposition", "cross_term")),
        "total_corrected_mse": float(
            _nested(record, "mse_decomposition", "total_corrected_mse")
        ),
        "mse_closure_residual": float(
            _nested(record, "mse_decomposition", "closure_residual")
        ),
        "integrated_rmse_vs_corrected_target": float(
            record["integrated_transmission_rmse_vs_corrected_target"]
        ),
        "last_layer_model_change_rmse": float(
            _nested(record, "last_layer_sensitivity", "model_predicted_change_rmse")
        ),
        "last_layer_training_physics_change_rmse": float(
            _nested(record, "last_layer_sensitivity", "training_physics_true_change_rmse")
        ),
        "last_layer_corrected_physics_change_rmse": float(
            _nested(record, "last_layer_sensitivity", "corrected_physics_true_change_rmse")
        ),
        "last_layer_permutation_delta_mse_vs_training_label": float(
            _nested(
                record,
                "last_layer_permutation_importance",
                "delta_mse_vs_training_label",
            )
        ),
        "best_epoch": int(record["best_epoch"]),
        "controlled_protocol_sha256": str(record["controlled_protocol_sha256"]),
        "design_sha256": str(_nested(record, "source_hashes", "thickness_nm.npy")),
        "split_sha256": str(_nested(record, "source_hashes", "split.npy")),
        "corrected_target_sha256": str(
            _nested(record, "source_hashes", "corrected_target_T.npy")
        ),
        "selected_split_index_content_sha256": str(
            _nested(record, "source_hashes", "selected_split_index_content")
        ),
        "metrics_path": str(path.resolve()),
    }


def load_rows(root: Path) -> list[dict[str, object]]:
    paths = sorted(root.resolve().rglob("metrics.json"))
    if not paths:
        raise FileNotFoundError(f"no metrics.json files found under {root.resolve()}")
    rows = [_audit_row(load_json(path), path) for path in paths]
    keys: set[tuple[int, str, int]] = set()
    for row in rows:
        key = (int(row["layers"]), str(row["label"]), int(row["seed"]))
        if key in keys:
            raise ValueError(f"duplicate surrogate run for N={key[0]}, {key[1]}, seed={key[2]}")
        keys.add(key)
    return sorted(rows, key=lambda row: (int(row["layers"]), str(row["label"]), int(row["seed"])))


def _write_dict_csv(path: Path, fieldnames: Iterable[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mean_std(values: list[float]) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    half_width = 1.96 * std / math.sqrt(array.size) if array.size > 1 else 0.0
    return mean, std, mean - half_width, mean + half_width


def _summaries(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["layers"]), str(row["label"]))].append(row)
    metrics = (
        "test_rmse_vs_training_label",
        "test_rmse_vs_corrected_target",
        "label_definition_rmse_vs_corrected_target",
        "integrated_rmse_vs_corrected_target",
        "last_layer_model_change_rmse",
        "last_layer_training_physics_change_rmse",
        "last_layer_corrected_physics_change_rmse",
        "last_layer_permutation_delta_mse_vs_training_label",
    )
    result: list[dict[str, object]] = []
    for (layers, label), group in sorted(grouped.items()):
        summary: dict[str, object] = {
            "layers": layers,
            "label": label,
            "replicates": len(group),
            "seeds": " ".join(str(item["seed"]) for item in group),
        }
        for metric in metrics:
            mean, std, lower, upper = _mean_std([float(item[metric]) for item in group])
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
            summary[f"{metric}_normal_95ci_lower"] = lower
            summary[f"{metric}_normal_95ci_upper"] = upper
        result.append(summary)
    return result


def _paired_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    lookup = {
        (int(row["layers"]), str(row["label"]), int(row["seed"])): row for row in rows
    }
    output: list[dict[str, object]] = []
    layer_seed = sorted({(int(row["layers"]), int(row["seed"])) for row in rows})
    legacy_label = "stage0_legacy_amplitude"
    corrected_label = "stage5_corrected_dispersive_power"
    for layers, seed in layer_seed:
        legacy = lookup.get((layers, legacy_label, seed))
        corrected = lookup.get((layers, corrected_label, seed))
        if legacy is None or corrected is None:
            continue
        output.append(
            {
                "layers": layers,
                "seed": seed,
                "legacy_surrogate_rmse_vs_legacy_label": legacy[
                    "test_rmse_vs_training_label"
                ],
                "legacy_label_definition_rmse_floor": legacy[
                    "label_definition_rmse_vs_corrected_target"
                ],
                "legacy_surrogate_rmse_vs_corrected_target": legacy[
                    "test_rmse_vs_corrected_target"
                ],
                "corrected_surrogate_rmse_vs_corrected_target": corrected[
                    "test_rmse_vs_corrected_target"
                ],
                "corrected_to_legacy_corrected_rmse_ratio": (
                    float(corrected["test_rmse_vs_corrected_target"])
                    / float(legacy["test_rmse_vs_corrected_target"])
                ),
                "legacy_last_layer_learned_change_rmse": legacy[
                    "last_layer_model_change_rmse"
                ],
                "corrected_last_layer_learned_change_rmse": corrected[
                    "last_layer_model_change_rmse"
                ],
                "corrected_last_layer_true_change_rmse": corrected[
                    "last_layer_corrected_physics_change_rmse"
                ],
            }
        )
    return output


def _paper_table(summaries: list[dict[str, object]], paired: list[dict[str, object]]) -> str:
    lines = [
        "# Matched surrogate pilot tables",
        "",
        "All values are test-set results. Mean ± sample standard deviation is across training seeds.",
        "",
        "| N | Training label | Replicates | RMSE vs own label | RMSE vs corrected physics | Label-definition RMSE |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| {layers} | {label} | {replicates} | {own:.6g} ± {own_std:.2g} | "
            "{corrected:.6g} ± {corrected_std:.2g} | {label_error:.6g} |".format(
                layers=row["layers"],
                label=row["label"],
                replicates=row["replicates"],
                own=row["test_rmse_vs_training_label_mean"],
                own_std=row["test_rmse_vs_training_label_std"],
                corrected=row["test_rmse_vs_corrected_target_mean"],
                corrected_std=row["test_rmse_vs_corrected_target_std"],
                label_error=row["label_definition_rmse_vs_corrected_target_mean"],
            )
        )
    lines.extend(
        [
            "",
            f"Paired legacy/corrected jobs available: {len(paired)}.",
            "",
            "The MSE decomposition in `surrogate_run_audit.csv` retains the signed cross term; "
            "therefore surrogate and label-definition errors should not be added as RMSE values.",
            "",
        ]
    )
    return "\n".join(lines)


def _figures(summaries: list[dict[str, object]], output: Path) -> list[Path]:
    matplotlib_cache = Path(tempfile.gettempdir()) / "physics_validated_tmm_matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "stage0_legacy_amplitude": "#C43C39",
        "stage5_corrected_dispersive_power": "#2A6FBB",
    }
    labels = {
        "stage0_legacy_amplitude": "Legacy-amplitude labels",
        "stage5_corrected_dispersive_power": "Corrected-power labels",
    }
    selected = [row for row in summaries if str(row["label"]) in colors]
    outputs: list[Path] = []

    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    for label in colors:
        group = sorted(
            (row for row in selected if row["label"] == label), key=lambda row: int(row["layers"])
        )
        if not group:
            continue
        x = [int(row["layers"]) for row in group]
        y = [float(row["test_rmse_vs_corrected_target_mean"]) for row in group]
        error = [float(row["test_rmse_vs_corrected_target_std"]) for row in group]
        axis.errorbar(x, y, yerr=error, marker="o", capsize=3, color=colors[label], label=labels[label])
        if label == "stage0_legacy_amplitude":
            floor = [float(row["label_definition_rmse_vs_corrected_target_mean"]) for row in group]
            axis.plot(x, floor, "--", color="#6A1B1A", label="Legacy label-definition RMSE")
    axis.set_xlabel("Number of layers, N")
    axis.set_ylabel("Test RMSE relative to corrected power T")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = output / f"surrogate_vs_physics_error.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        outputs.append(path)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    for label in colors:
        group = sorted(
            (row for row in selected if row["label"] == label), key=lambda row: int(row["layers"])
        )
        if not group:
            continue
        x = [int(row["layers"]) for row in group]
        learned = [float(row["last_layer_model_change_rmse_mean"]) for row in group]
        learned_std = [float(row["last_layer_model_change_rmse_std"]) for row in group]
        axis.errorbar(
            x,
            learned,
            yerr=learned_std,
            marker="o",
            capsize=3,
            color=colors[label],
            label=f"Learned: {labels[label]}",
        )
    corrected_group = sorted(
        (row for row in selected if row["label"] == "stage5_corrected_dispersive_power"),
        key=lambda row: int(row["layers"]),
    )
    if corrected_group:
        axis.plot(
            [int(row["layers"]) for row in corrected_group],
            [float(row["last_layer_corrected_physics_change_rmse_mean"]) for row in corrected_group],
            "k--",
            marker="s",
            label="Corrected TMM truth",
        )
    axis.axhline(0.0, color="0.6", linewidth=0.8)
    axis.set_xlabel("Number of layers, N")
    axis.set_ylabel("RMSE response change for +1 nm final layer")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = output / f"learned_final_layer_sensitivity.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        outputs.append(path)
    plt.close(fig)
    return outputs


def aggregate(args: argparse.Namespace) -> Path:
    rows = load_rows(args.root)
    if args.expected_layers is not None:
        found = sorted({int(row["layers"]) for row in rows})
        expected = sorted(set(args.expected_layers))
        if found != expected:
            raise ValueError(f"layer-count mismatch: expected {expected}, found {found}")
    if args.expected_labels is not None:
        found = sorted({str(row["label"]) for row in rows})
        expected = sorted(set(args.expected_labels))
        if found != expected:
            raise ValueError(f"label mismatch: expected {expected}, found {found}")
    if args.expected_seeds is not None:
        expected_keys = {
            (layer, label, seed)
            for layer in sorted({int(row["layers"]) for row in rows})
            for label in sorted({str(row["label"]) for row in rows})
            for seed in set(args.expected_seeds)
        }
        found_keys = {
            (int(row["layers"]), str(row["label"]), int(row["seed"])) for row in rows
        }
        if found_keys != expected_keys:
            missing = sorted(expected_keys - found_keys)
            extra = sorted(found_keys - expected_keys)
            raise ValueError(f"replicate matrix mismatch; missing={missing}, extra={extra}")
    maximum_closure = max(abs(float(row["mse_closure_residual"])) for row in rows)
    if maximum_closure > args.closure_tolerance:
        raise ValueError(
            f"MSE decomposition closure residual {maximum_closure:.3g} exceeds "
            f"{args.closure_tolerance:.3g}"
        )
    for layers in sorted({int(row["layers"]) for row in rows}):
        layer_rows = [row for row in rows if int(row["layers"]) == layers]
        controlled_fields = (
            "controlled_protocol_sha256",
            "design_sha256",
            "split_sha256",
            "corrected_target_sha256",
            "selected_split_index_content_sha256",
        )
        for field in controlled_fields:
            values = {str(row[field]) for row in layer_rows}
            if len(values) != 1:
                raise ValueError(
                    f"N={layers} jobs do not share the controlled field {field}: {values}"
                )

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{output} is not empty; choose another path or pass --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    _write_dict_csv(output / "surrogate_run_audit.csv", AUDIT_COLUMNS, rows)
    summaries = _summaries(rows)
    summary_fields = list(summaries[0])
    _write_dict_csv(output / "surrogate_summary.csv", summary_fields, summaries)
    paired = _paired_rows(rows)
    if paired:
        _write_dict_csv(output / "paired_physics_label_comparison.csv", list(paired[0]), paired)
    (output / "paper_tables.md").write_text(
        _paper_table(summaries, paired), encoding="utf-8"
    )
    figure_paths = [] if args.no_figures else _figures(summaries, output)
    generated = [
        output / "surrogate_run_audit.csv",
        output / "surrogate_summary.csv",
        output / "paper_tables.md",
        *figure_paths,
    ]
    if paired:
        generated.append(output / "paired_physics_label_comparison.csv")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runs": len(rows),
        "layer_counts": sorted({int(row["layers"]) for row in rows}),
        "labels": sorted({str(row["label"]) for row in rows}),
        "seeds": sorted({int(row["seed"]) for row in rows}),
        "paired_legacy_corrected_runs": len(paired),
        "maximum_absolute_mse_closure_residual": maximum_closure,
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in generated
        },
    }
    manifest_path = output / "surrogate_analysis_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.archive:
        shutil.make_archive(str(output), "zip", root_dir=output.parent, base_dir=output.name)
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-layers", type=int, nargs="+")
    parser.add_argument("--expected-labels", choices=LABEL_STAGES, nargs="+")
    parser.add_argument("--expected-seeds", type=int, nargs="+")
    parser.add_argument("--closure-tolerance", type=float, default=1e-10)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.closure_tolerance <= 0.0:
        parser.error("closure-tolerance must be positive")
    return args


def main() -> None:
    print(aggregate(parse_args()))


if __name__ == "__main__":
    main()
