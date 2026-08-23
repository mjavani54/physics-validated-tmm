"""Aggregate physics validation and error decomposition across layer counts.

This script intentionally reads metadata and decomposition files only.  It does
not load the large R, T, or A response matrices.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


INCREMENTAL_METRICS = (
    "amplitude_to_squared_amplitude",
    "exit_flux_normalization",
    "finite_last_layer_and_air_exit",
    "correct_SiO2_constant_index",
    "material_dispersion",
)
CUMULATIVE_METRICS = (
    "legacy_amplitude_to_final_dispersive_power",
    "legacy_flux_power_to_final_dispersive_power",
)
LAST_LAYER_METRICS = (
    "legacy_last_layer_effect",
    "corrected_last_layer_effect",
)
ALL_METRICS = INCREMENTAL_METRICS + CUMULATIVE_METRICS + LAST_LAYER_METRICS

DISPLAY_LABELS = {
    "amplitude_to_squared_amplitude": "Amplitude → squared amplitude",
    "exit_flux_normalization": "Exit-flux normalization",
    "finite_last_layer_and_air_exit": "Finite last layer + air exit",
    "correct_SiO2_constant_index": "Correct SiO₂ constant index",
    "material_dispersion": "Material dispersion",
    "legacy_amplitude_to_final_dispersive_power": "Legacy amplitude → final power",
    "legacy_flux_power_to_final_dispersive_power": "Legacy flux power → final power",
    "legacy_last_layer_effect": "Legacy model",
    "corrected_last_layer_effect": "Corrected model",
}


@dataclass(frozen=True)
class DatasetRecord:
    directory: Path
    layers: int
    metadata: dict[str, object]
    workflow: dict[str, object]
    decomposition: dict[str, object]
    values: np.ndarray


def _load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read valid JSON from {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_paths(directory: Path) -> dict[str, Path]:
    return {
        "metadata": directory / "metadata.json",
        "workflow": directory / "workflow_summary.json",
        "decomposition": directory
        / "decomposition"
        / "error_decomposition_summary.json",
        "per_sample": directory
        / "decomposition"
        / "error_decomposition_per_sample.csv",
    }


def discover_datasets(root: Path, explicit: Iterable[Path] | None) -> list[Path]:
    if explicit:
        candidates = [path.resolve() for path in explicit]
    else:
        candidates = sorted(
            {path.parent.resolve() for path in root.resolve().rglob("workflow_summary.json")}
        )
    valid: list[Path] = []
    incomplete: list[str] = []
    for directory in candidates:
        required = _required_paths(directory)
        missing = [name for name, path in required.items() if not path.is_file()]
        if missing:
            if explicit:
                incomplete.append(f"{directory}: missing {', '.join(missing)}")
            continue
        valid.append(directory)
    if incomplete:
        raise FileNotFoundError("incomplete dataset directories:\n" + "\n".join(incomplete))
    if not valid:
        raise FileNotFoundError(
            f"no completed TMM dataset directories were found under {root.resolve()}"
        )
    return valid


def _load_per_sample(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream), None)
    if header is None:
        raise ValueError(f"empty decomposition CSV: {path}")
    missing = [name for name in ALL_METRICS if name not in header]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    columns = [header.index(name) for name in ALL_METRICS]
    values = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        usecols=columns,
        ndmin=2,
    )
    if values.shape[1] != len(ALL_METRICS) or values.shape[0] == 0:
        raise ValueError(f"unexpected decomposition shape in {path}: {values.shape}")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(f"decomposition values must be finite and non-negative: {path}")
    return values


def load_record(directory: Path) -> DatasetRecord:
    paths = _required_paths(directory)
    metadata = _load_json(paths["metadata"])
    workflow = _load_json(paths["workflow"])
    decomposition = _load_json(paths["decomposition"])
    values = _load_per_sample(paths["per_sample"])
    try:
        layers = int(metadata["layers"])
        generated_samples = int(metadata["samples"])
        analyzed_samples = int(decomposition["samples_analyzed"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid layer/sample metadata in {directory}") from error
    if layers < 1 or generated_samples < 1 or analyzed_samples < 1:
        raise ValueError(f"non-positive layer/sample count in {directory}")
    if values.shape[0] != analyzed_samples:
        raise ValueError(
            f"{directory}: per-sample rows={values.shape[0]}, "
            f"but summary reports {analyzed_samples}"
        )
    if int(decomposition.get("layers", -1)) != layers:
        raise ValueError(f"layer-count mismatch between metadata and decomposition: {directory}")
    return DatasetRecord(directory, layers, metadata, workflow, decomposition, values)


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "maximum": float(np.max(values)),
    }


def block_bootstrap_mean_ci(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    blocks: int,
    replicates: int,
    confidence: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return block-bootstrap confidence limits for every value column."""

    n_samples, n_metrics = values.shape
    n_blocks = min(blocks, n_samples)
    split_indices = np.array_split(np.arange(n_samples), n_blocks)
    block_sums = np.stack([values[index].sum(axis=0) for index in split_indices])
    block_counts = np.asarray([index.size for index in split_indices], dtype=float)
    bootstrap_means = np.empty((replicates, n_metrics), dtype=float)
    for start in range(0, replicates, 256):
        stop = min(start + 256, replicates)
        selected = rng.integers(0, n_blocks, size=(stop - start, n_blocks))
        sampled_sums = block_sums[selected].sum(axis=1)
        sampled_counts = block_counts[selected].sum(axis=1)
        bootstrap_means[start:stop] = sampled_sums / sampled_counts[:, None]
    alpha = 1.0 - confidence
    lower = np.quantile(bootstrap_means, alpha / 2.0, axis=0)
    upper = np.quantile(bootstrap_means, 1.0 - alpha / 2.0, axis=0)
    return lower, upper


def _summary_mean(record: DatasetRecord, metric: str) -> float:
    if metric in INCREMENTAL_METRICS:
        group = "incremental_corrections"
    elif metric in CUMULATIVE_METRICS:
        group = "cumulative_error"
    else:
        group = metric
        try:
            return float(record.decomposition[group]["mean"])  # type: ignore[index]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"missing {metric} summary in {record.directory}") from error
    try:
        return float(record.decomposition[group][metric]["mean"])  # type: ignore[index]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"missing {metric} summary in {record.directory}") from error


def validate_records(
    records: list[DatasetRecord],
    expected_layers: list[int] | None,
    *,
    allow_mixed_parity: bool,
) -> list[str]:
    if len(records) < 2:
        raise ValueError("cross-layer analysis requires at least two layer counts")
    layers = [record.layers for record in records]
    duplicates = sorted({layer for layer in layers if layers.count(layer) > 1})
    if duplicates:
        details = [
            f"N={layer}: "
            + ", ".join(str(record.directory) for record in records if record.layers == layer)
            for layer in duplicates
        ]
        raise ValueError(
            "multiple datasets were found for the same layer count; use --datasets "
            "to select one explicitly:\n" + "\n".join(details)
        )
    if expected_layers is not None:
        if len(expected_layers) != len(set(expected_layers)):
            raise ValueError("--expected-layers contains duplicates")
        found = set(layers)
        expected = set(expected_layers)
        if found != expected:
            missing = sorted(expected - found)
            extra = sorted(found - expected)
            raise ValueError(
                f"layer-count audit failed; missing={missing or 'none'}, "
                f"unexpected={extra or 'none'}"
            )

    parities = {layer % 2 for layer in layers}
    if len(parities) > 1 and not allow_mixed_parity:
        raise ValueError(
            "mixed even/odd layer counts are not a clean scaling series: with an "
            "alternating stack they change the exit-side material and confound the "
            "layer-count effect. Correct a possible layer-count typo or pass "
            "--allow-mixed-parity only for an explicitly stratified analysis."
        )

    start_materials: set[str] = set()
    for record in records:
        sequence = record.metadata.get("layer_materials_from_incident_side")
        if not isinstance(sequence, list) or len(sequence) != record.layers:
            raise ValueError(f"invalid material sequence in {record.directory}")
        start_materials.add(str(sequence[0]))
    if len(start_materials) != 1:
        raise ValueError(f"starting material differs across datasets: {start_materials}")

    strict_fields = (
        "geometry",
        "incidence",
        "coherence",
        "n_incident",
        "n_substrate",
        "wavelength_min_nm",
        "wavelength_max_nm",
        "wavelength_step_nm",
        "material_model",
        "thickness_source",
    )
    first = records[0]
    errors: list[str] = []
    for field in strict_fields:
        reference = first.metadata.get(field)
        for record in records[1:]:
            if record.metadata.get(field) != reference:
                errors.append(
                    f"{field} differs: N={first.layers} has {reference!r}, "
                    f"N={record.layers} has {record.metadata.get(field)!r}"
                )
    if errors:
        raise ValueError("datasets are not physically comparable:\n" + "\n".join(errors))

    warnings: list[str] = []
    warnings.append(
        "Designs at different layer counts are not treated as paired observations, "
        "even if the same random seed was used."
    )
    if len(parities) > 1:
        warnings.append(
            "Mixed layer-count parity was explicitly allowed. Interpret trends only "
            "after stratifying or controlling for the exit-side material."
        )
    seeds = {record.metadata.get("seed") for record in records}
    if len(seeds) > 1:
        warnings.append(
            "Different random seeds were used across layer counts. This is acceptable "
            "for independent comparisons, but the datasets are not paired across N."
        )
    for record in records:
        computed = np.mean(record.values, axis=0)
        for index, metric in enumerate(ALL_METRICS):
            reported = _summary_mean(record, metric)
            if not np.isclose(computed[index], reported, rtol=1e-10, atol=1e-12):
                raise ValueError(
                    f"{record.directory}: reported and per-sample means disagree for "
                    f"{metric} ({reported} versus {computed[index]})"
                )
        legacy_max = float(np.max(record.values[:, ALL_METRICS.index(
            "legacy_last_layer_effect"
        )]))
        if legacy_max > 1e-14:
            warnings.append(
                f"N={record.layers}: legacy last-layer effect is not numerically zero "
                f"(maximum={legacy_max:.3e})."
            )
        residual = float(record.workflow.get("maximum_stored_energy_residual", math.nan))
        if not np.isfinite(residual) or residual > 1e-6:
            warnings.append(
                f"N={record.layers}: stored energy residual is {residual!r}; inspect it."
            )
    return warnings


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) == 0.0 or np.std(second) == 0.0:
        return math.nan
    return float(np.corrcoef(first, second)[0, 1])


def _write_markdown_tables(
    path: Path,
    layers: list[int],
    metric_rows: list[dict[str, object]],
) -> None:
    lookup = {(int(row["layers"]), str(row["metric"])): row for row in metric_rows}
    lines = [
        "# Cross-layer paper tables",
        "",
        "Values are mean per-spectrum RMSE with block-bootstrap confidence intervals.",
        "",
    ]
    groups = (
        ("Incremental corrections", INCREMENTAL_METRICS),
        ("Cumulative errors", CUMULATIVE_METRICS),
        ("Last-layer sensitivity", LAST_LAYER_METRICS),
    )
    for title, metrics in groups:
        lines.extend([f"## {title}", ""])
        lines.append("| Layers | " + " | ".join(DISPLAY_LABELS[m] for m in metrics) + " |")
        lines.append("| ---: | " + " | ".join("---:" for _ in metrics) + " |")
        for layer in layers:
            cells: list[str] = []
            for metric in metrics:
                row = lookup[(layer, metric)]
                cells.append(
                    f"{float(row['mean']):.6g} "
                    f"[{float(row['ci_lower']):.6g}, {float(row['ci_upper']):.6g}]"
                )
            lines.append(f"| {layer} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_figures(
    output: Path,
    layers: np.ndarray,
    metric_rows: list[dict[str, object]],
) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "matplotlib is required for figures; install the repository dependencies "
            "or pass --no-figures"
        ) from error

    lookup = {(int(row["layers"]), str(row["metric"])): row for row in metric_rows}
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )

    def plot_group(
        metrics: tuple[str, ...], filename: str, ylabel: str
    ) -> list[Path]:
        figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        markers = ("o", "s", "^", "D", "v", "P", "X")
        for index, metric in enumerate(metrics):
            rows = [lookup[(int(layer), metric)] for layer in layers]
            mean = np.asarray([float(row["mean"]) for row in rows])
            lower = np.asarray([float(row["ci_lower"]) for row in rows])
            upper = np.asarray([float(row["ci_upper"]) for row in rows])
            axis.plot(
                layers,
                mean,
                marker=markers[index % len(markers)],
                linewidth=1.7,
                markersize=5,
                label=DISPLAY_LABELS[metric],
            )
            axis.fill_between(layers, lower, upper, alpha=0.14)
        axis.set_xlabel("Number of layers, N")
        axis.set_ylabel(ylabel)
        axis.set_xticks(layers)
        axis.grid(True, alpha=0.22)
        axis.legend(frameon=False, fontsize=8.5)
        png = output / f"{filename}.png"
        pdf = output / f"{filename}.pdf"
        figure.savefig(png)
        figure.savefig(pdf)
        plt.close(figure)
        return [png, pdf]

    paths: list[Path] = []
    paths.extend(
        plot_group(
            INCREMENTAL_METRICS,
            "figure_incremental_corrections_vs_layers",
            "Mean per-spectrum RMSE",
        )
    )
    paths.extend(
        plot_group(
            CUMULATIVE_METRICS,
            "figure_cumulative_error_vs_layers",
            "Mean cumulative per-spectrum RMSE",
        )
    )
    paths.extend(
        plot_group(
            LAST_LAYER_METRICS,
            "figure_last_layer_sensitivity_vs_layers",
            "Mean RMSE after +1 nm last-layer perturbation",
        )
    )
    return paths


def analyze(args: argparse.Namespace) -> Path:
    directories = discover_datasets(args.root, args.datasets)
    records = sorted((load_record(path) for path in directories), key=lambda item: item.layers)
    warnings = validate_records(
        records,
        args.expected_layers,
        allow_mixed_parity=args.allow_mixed_parity,
    )

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{output} is not empty; choose another directory or pass --overwrite"
        )
    output.mkdir(parents=True, exist_ok=True)

    audit_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(args.seed)
    for record in records:
        lower, upper = block_bootstrap_mean_ci(
            record.values,
            rng=rng,
            blocks=args.bootstrap_blocks,
            replicates=args.bootstrap_replicates,
            confidence=args.confidence,
        )
        audit_rows.append(
            {
                "layers": record.layers,
                "generated_samples": int(record.metadata["samples"]),
                "decomposition_samples": int(record.decomposition["samples_analyzed"]),
                "thickness_min_nm_observed": float(record.metadata["thickness_min_nm"]),
                "thickness_max_nm_observed": float(record.metadata["thickness_max_nm"]),
                "wavelength_min_nm": float(record.metadata["wavelength_min_nm"]),
                "wavelength_max_nm": float(record.metadata["wavelength_max_nm"]),
                "wavelength_step_nm": float(record.metadata["wavelength_step_nm"]),
                "material_model": record.metadata["material_model"],
                "seed": record.metadata["seed"],
                "first_material": record.metadata[
                    "layer_materials_from_incident_side"
                ][0],
                "last_material": record.metadata[
                    "layer_materials_from_incident_side"
                ][-1],
                "energy_residual": float(
                    record.workflow["maximum_stored_energy_residual"]
                ),
                "dataset_directory": str(record.directory),
            }
        )
        for index, metric in enumerate(ALL_METRICS):
            statistics = _distribution(record.values[:, index])
            metric_rows.append(
                {
                    "layers": record.layers,
                    "group": (
                        "incremental"
                        if metric in INCREMENTAL_METRICS
                        else "cumulative"
                        if metric in CUMULATIVE_METRICS
                        else "last_layer"
                    ),
                    "metric": metric,
                    **statistics,
                    "ci_confidence": args.confidence,
                    "ci_lower": float(lower[index]),
                    "ci_upper": float(upper[index]),
                    "bootstrap_method": "nonparametric block bootstrap of sample means",
                    "bootstrap_blocks": min(args.bootstrap_blocks, record.values.shape[0]),
                    "bootstrap_replicates": args.bootstrap_replicates,
                }
            )

    audit_fields = list(audit_rows[0])
    metric_fields = list(metric_rows[0])
    audit_path = output / "dataset_audit.csv"
    metrics_path = output / "cross_layer_metric_summary.csv"
    _write_csv(audit_path, audit_rows, audit_fields)
    _write_csv(metrics_path, metric_rows, metric_fields)

    layer_array = np.asarray([record.layers for record in records], dtype=float)
    trend_rows: list[dict[str, object]] = []
    for metric in ALL_METRICS:
        rows = [row for row in metric_rows if row["metric"] == metric]
        means = np.asarray([float(row["mean"]) for row in rows])
        slope, intercept = np.polyfit(layer_array, means, 1)
        percent_change = (
            math.nan
            if means[0] == 0.0
            else float(100.0 * (means[-1] - means[0]) / means[0])
        )
        trend_rows.append(
            {
                "metric": metric,
                "slope_per_layer": float(slope),
                "intercept": float(intercept),
                "pearson_r": _correlation(layer_array, means),
                "spearman_rho": _correlation(_ranks(layer_array), _ranks(means)),
                "first_layer_count": int(layer_array[0]),
                "last_layer_count": int(layer_array[-1]),
                "percent_change_first_to_last": percent_change,
                "interpretation": "descriptive across layer counts; not an inferential p-value",
            }
        )
    trends_path = output / "cross_layer_trends.csv"
    _write_csv(trends_path, trend_rows, list(trend_rows[0]))

    tables_path = output / "paper_tables.md"
    _write_markdown_tables(
        tables_path,
        [record.layers for record in records],
        metric_rows,
    )

    figure_paths: list[Path] = []
    if not args.no_figures:
        figure_paths = _make_figures(output, layer_array, metric_rows)

    summary_path = output / "cross_layer_analysis_summary.json"
    summary = {
        "analysis": "cross-layer TMM physics audit and error decomposition",
        "layer_counts": [record.layers for record in records],
        "dataset_count": len(records),
        "warnings": warnings,
        "mixed_parity_allowed": args.allow_mixed_parity,
        "strict_comparability_fields": {
            field: records[0].metadata.get(field)
            for field in (
                "geometry",
                "incidence",
                "coherence",
                "n_incident",
                "n_substrate",
                "wavelength_min_nm",
                "wavelength_max_nm",
                "wavelength_step_nm",
                "material_model",
                "thickness_source",
            )
        },
        "uncertainty": {
            "method": "nonparametric block bootstrap of sample means",
            "confidence": args.confidence,
            "requested_blocks": args.bootstrap_blocks,
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
        },
        "outputs": [
            audit_path.name,
            metrics_path.name,
            trends_path.name,
            tables_path.name,
            *[path.name for path in figure_paths],
        ],
        "scientific_note": (
            "Cross-layer trends are descriptive because the number of layer counts is "
            "small. Confidence intervals quantify uncertainty across structures within "
            "each layer count, not uncertainty in a universal law of layer-count scaling."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    manifest_files = [audit_path, metrics_path, trends_path, tables_path, summary_path]
    manifest_files.extend(figure_paths)
    manifest = {
        path.name: {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
        for path in manifest_files
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if args.archive:
        shutil.make_archive(str(output), "zip", root_dir=output.parent, base_dir=output.name)
    print("\nCROSS-LAYER ANALYSIS COMPLETED")
    print(f"Layer counts: {[record.layers for record in records]}")
    print(f"Output: {output}")
    if warnings:
        print(f"Warnings: {len(warnings)} (see {summary_path.name})")
    if args.archive:
        print(f"Archive: {output}.zip")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="root searched recursively for completed dataset directories",
    )
    parser.add_argument(
        "--datasets",
        type=Path,
        nargs="+",
        help="explicit dataset directories; disables recursive discovery",
    )
    parser.add_argument(
        "--expected-layers",
        type=int,
        nargs="+",
        help="exact layer counts required after discovery, such as 8 10 12 14 16 18 20",
    )
    parser.add_argument("--output", type=Path, default=Path("multilayer_analysis"))
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-blocks", type=int, default=200)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260822)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument(
        "--allow-mixed-parity",
        action="store_true",
        help=(
            "allow even and odd layer counts despite the resulting exit-material "
            "confound; use only for an explicitly stratified analysis"
        ),
    )
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error("bootstrap-replicates must be at least 100")
    if args.bootstrap_blocks < 2:
        parser.error("bootstrap-blocks must be at least 2")
    if not 0.5 < args.confidence < 1.0:
        parser.error("confidence must be between 0.5 and 1")
    if args.expected_layers is not None and any(layer < 1 for layer in args.expected_layers):
        parser.error("expected layer counts must be positive")
    return args


def main() -> None:
    analyze(parse_args())


if __name__ == "__main__":
    main()
