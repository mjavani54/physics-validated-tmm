#!/usr/bin/env python3
"""Final audit and publication analysis for the 7-layer-count surrogate matrix."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy import stats


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = Path(
    os.environ.get(
        "TMM_SURROGATE_INPUT_ROOT",
        REPOSITORY_ROOT / "surrogate_full_results",
    )
).expanduser()
INPUT_ARCHIVE_TEXT = os.environ.get("TMM_SURROGATE_INPUT_ARCHIVE")
INPUT_ARCHIVE = (
    Path(INPUT_ARCHIVE_TEXT).expanduser() if INPUT_ARCHIVE_TEXT else None
)
OUTPUT_ROOT = Path(
    os.environ.get(
        "TMM_SURROGATE_ANALYSIS_OUTPUT",
        REPOSITORY_ROOT / "paper_analysis_output",
    )
).expanduser()
FIGURE_ROOT = OUTPUT_ROOT / "figures"

EXPECTED_LAYERS = [8, 10, 12, 14, 16, 18, 20]
EXPECTED_LABELS = ["stage0_legacy_amplitude", "stage5_corrected_dispersive_power"]
EXPECTED_SEEDS = [1, 2, 3, 4, 5]
LEGACY = "stage0_legacy_amplitude"
CORRECTED = "stage5_corrected_dispersive_power"
LABEL_SHORT = {LEGACY: "Legacy amplitude", CORRECTED: "Corrected power"}

COLOR_LEGACY = "#D55E00"
COLOR_CORRECTED = "#0072B2"
COLOR_FLOOR = "#666666"
COLOR_GREEN = "#009E73"
COLOR_PURPLE = "#7A5195"


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stat(values):
    values = np.asarray(list(values), dtype=float)
    n = int(values.size)
    avg = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n else math.nan
    tcrit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else math.nan
    return {
        "n": n,
        "mean": avg,
        "sd": sd,
        "sem": sem,
        "ci95_low": avg - tcrit * sem if n > 1 else avg,
        "ci95_high": avg + tcrit * sem if n > 1 else avg,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else math.nan


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def flatten_stats(prefix, values):
    return {f"{prefix}_{key}": value for key, value in stat(values).items()}


OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(exist_ok=True)

manifest = load_json(INPUT_ROOT / "matrix_manifest.json")
expected_grid = {
    (layers, label, seed)
    for layers in EXPECTED_LAYERS
    for label in EXPECTED_LABELS
    for seed in EXPECTED_SEEDS
}
manifest_grid = {
    (int(job["layers"]), job["label"], int(job["seed"])) for job in manifest["jobs"]
}
if manifest_grid != expected_grid:
    raise RuntimeError(
        f"Manifest grid mismatch: missing={sorted(expected_grid-manifest_grid)}, "
        f"extra={sorted(manifest_grid-expected_grid)}"
    )

audit_issues = []
job_records = []
permutation_records = []
spectral_records = []
provenance = defaultdict(lambda: defaultdict(set))

for job in manifest["jobs"]:
    layers = int(job["layers"])
    label = job["label"]
    seed = int(job["seed"])
    job_name = Path(job["output"]).name
    job_path = INPUT_ROOT / job_name
    required = [
        "metrics.json",
        "training_history.csv",
        "layer_permutation_importance.csv",
        "per_wavelength_rmse.csv",
        "test_error_arrays.npz",
    ]
    missing_files = [
        filename for filename in required if not (job_path / filename).is_file()
    ]
    for filename in missing_files:
        audit_issues.append(f"Missing {job_name}/{filename}")
    if missing_files:
        continue

    metrics = load_json(job_path / "metrics.json")
    history_raw = load_csv(job_path / "training_history.csv")
    history = [
        {
            "epoch": int(row["epoch"]),
            "train": float(row["train_normalized_mse"]),
            "validation": float(row["validation_normalized_mse"]),
            "new_best": int(row["new_best"]),
        }
        for row in history_raw
    ]
    if metrics["status"] != "complete" or job["status"] != "complete":
        audit_issues.append(f"Incomplete status for {job_name}")
    if len(history) != int(metrics["epochs_completed"]):
        audit_issues.append(f"History length mismatch for {job_name}")

    optimization = metrics["optimization"]
    epochs_completed = int(metrics["epochs_completed"])
    max_epochs = int(optimization["maximum_epochs"])
    best_epoch = int(metrics["best_epoch"])
    best_val = float(metrics["best_validation_normalized_mse"])
    checkpoint_val = history[best_epoch - 1]["validation"]
    if not math.isclose(best_val, checkpoint_val, rel_tol=0, abs_tol=2e-8):
        audit_issues.append(f"Best-checkpoint validation mismatch for {job_name}")

    cutoff = max(1, epochs_completed - 20)
    prior_values = [row["validation"] for row in history if row["epoch"] <= cutoff]
    prior_best = min(prior_values) if prior_values else best_val
    tail_gain = max(0.0, safe_ratio(prior_best - best_val, prior_best))
    early_stopped = epochs_completed < max_epochs
    practical_plateau = early_stopped or tail_gain < 0.01

    sensitivity = metrics["last_layer_sensitivity"]
    pred_change = float(sensitivity["model_predicted_change_rmse"])
    corrected_true = float(sensitivity["corrected_physics_true_change_rmse"])
    training_true = float(sensitivity["training_physics_true_change_rmse"])
    corrected_error = float(
        sensitivity["model_change_error_vs_corrected_physics_rmse"]
    )
    if pred_change > 0 and corrected_true > 0:
        sensitivity_cosine = (
            pred_change**2 + corrected_true**2 - corrected_error**2
        ) / (2 * pred_change * corrected_true)
        sensitivity_cosine = float(np.clip(sensitivity_cosine, -1.0, 1.0))
    else:
        sensitivity_cosine = math.nan

    perm_rows = load_csv(job_path / "layer_permutation_importance.csv")
    perm_metric = (
        "delta_mse_vs_training_label" if label == LEGACY else "delta_mse_vs_corrected_target"
    )
    perm_values = [
        (int(row["layer_from_incident_side"]), float(row[perm_metric]))
        for row in perm_rows
    ]
    perm_sorted = sorted(perm_values, key=lambda item: item[1], reverse=True)
    last_perm = next(value for index, value in perm_values if index == layers)
    last_perm_rank = next(
        rank for rank, (index, _) in enumerate(perm_sorted, start=1) if index == layers
    )
    last_perm_percentile = (
        (layers - last_perm_rank) / (layers - 1) if layers > 1 else 1.0
    )
    for row in perm_rows:
        permutation_records.append(
            {
                "layers": layers,
                "label": label,
                "seed": seed,
                "layer_from_incident_side": int(row["layer_from_incident_side"]),
                "delta_mse_vs_training_label": float(
                    row["delta_mse_vs_training_label"]
                ),
                "delta_mse_vs_corrected_target": float(
                    row["delta_mse_vs_corrected_target"]
                ),
                "analysis_delta_mse": float(row[perm_metric]),
            }
        )

    spectral_rows = load_csv(job_path / "per_wavelength_rmse.csv")
    for row in spectral_rows:
        spectral_records.append(
            {
                "layers": layers,
                "label": label,
                "seed": seed,
                "wavelength_nm": float(row["wavelength_nm"]),
                "rmse_vs_training_label": float(row["rmse_vs_training_label"]),
                "rmse_vs_corrected_target": float(row["rmse_vs_corrected_target"]),
            }
        )

    decomposition = metrics["mse_decomposition"]
    source_hashes = metrics["source_hashes"]
    record = {
        "job": job_name,
        "layers": layers,
        "label": label,
        "label_short": LABEL_SHORT[label],
        "seed": seed,
        "status": metrics["status"],
        "hidden_layers": int(metrics["architecture"]["hidden_layers"]),
        "hidden_width": int(metrics["architecture"]["hidden_width"]),
        "parameters": int(metrics["architecture"]["parameters"]),
        "epochs_completed": epochs_completed,
        "maximum_epochs": max_epochs,
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "hit_epoch_cap": epochs_completed == max_epochs,
        "tail20_validation_gain_fraction": tail_gain,
        "practical_plateau": practical_plateau,
        "best_validation_normalized_mse": best_val,
        "last_train_normalized_mse": history[-1]["train"],
        "last_validation_normalized_mse": history[-1]["validation"],
        "test_rmse_vs_training_label": float(metrics["test_rmse_vs_training_label"]),
        "test_rmse_vs_corrected_target": float(
            metrics["test_rmse_vs_corrected_target"]
        ),
        "integrated_rmse_vs_corrected_target": float(
            metrics["integrated_transmission_rmse_vs_corrected_target"]
        ),
        "label_definition_rmse_vs_corrected_target": float(
            metrics["label_definition_rmse_vs_corrected_target"]
        ),
        "surrogate_mse": float(decomposition["surrogate_mse"]),
        "label_definition_mse": float(decomposition["label_definition_mse"]),
        "cross_term": float(decomposition["cross_term"]),
        "total_corrected_mse": float(decomposition["total_corrected_mse"]),
        "reconstructed_total_mse": float(decomposition["reconstructed_total_mse"]),
        "closure_residual": float(decomposition["closure_residual"]),
        "last_layer_predicted_change_rmse": pred_change,
        "last_layer_corrected_true_change_rmse": corrected_true,
        "last_layer_training_true_change_rmse": training_true,
        "last_layer_change_error_vs_corrected_rmse": corrected_error,
        "last_layer_magnitude_ratio_vs_corrected": safe_ratio(
            pred_change, corrected_true
        ),
        "last_layer_normalized_error_vs_corrected": safe_ratio(
            corrected_error, corrected_true
        ),
        "last_layer_sensitivity_cosine": sensitivity_cosine,
        "last_layer_permutation_delta_mse": last_perm,
        "last_layer_permutation_rank": last_perm_rank,
        "last_layer_permutation_percentile": last_perm_percentile,
        "selected_train": int(metrics["split_counts"]["selected"]["train"]),
        "selected_validation": int(
            metrics["split_counts"]["selected"]["validation"]
        ),
        "selected_test": int(metrics["split_counts"]["selected"]["test"]),
        "available_train": int(metrics["split_counts"]["available"]["train"]),
        "available_validation": int(
            metrics["split_counts"]["available"]["validation"]
        ),
        "available_test": int(metrics["split_counts"]["available"]["test"]),
        "controlled_protocol_sha256": metrics["controlled_protocol_sha256"],
        "selected_index_hash": source_hashes["selected_split_index_content"],
        "corrected_target_hash": source_hashes["corrected_target_T.npy"],
        "design_hash": source_hashes["thickness_nm.npy"],
        "split_hash": source_hashes["split.npy"],
        "training_label_hash": source_hashes["training_label"],
        "torch_version": metrics["torch_version"],
        "cuda_device_name": metrics["cuda_device_name"],
    }
    job_records.append(record)

    for key in (
        "controlled_protocol_sha256",
        "selected_index_hash",
        "corrected_target_hash",
        "design_hash",
        "split_hash",
        "torch_version",
        "cuda_device_name",
    ):
        provenance[layers][key].add(record[key])


log_findings = []
for log_path in sorted((INPUT_ROOT / "_logs").glob("*.log")):
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for pattern in (r"Traceback", r"RuntimeWarning", r"UserWarning", r"\bnan\b", r"\binf\b"):
        if re.search(pattern, text, flags=re.IGNORECASE):
            log_findings.append({"log": log_path.name, "pattern": pattern})

if len(job_records) != 70:
    audit_issues.append(f"Expected 70 parsed jobs, found {len(job_records)}")

for layers in EXPECTED_LAYERS:
    layer_rows = [row for row in job_records if row["layers"] == layers]
    for key in (
        "selected_index_hash",
        "corrected_target_hash",
        "design_hash",
        "split_hash",
        "torch_version",
        "cuda_device_name",
    ):
        if len({row[key] for row in layer_rows}) != 1:
            audit_issues.append(f"N={layers}: nonunique {key}")
    if len({row["controlled_protocol_sha256"] for row in layer_rows}) != 1:
        audit_issues.append(f"N={layers}: nonunique controlled protocol")
    if any(
        (row["selected_train"], row["selected_validation"], row["selected_test"])
        != (40000, 5000, 5000)
        for row in layer_rows
    ):
        audit_issues.append(f"N={layers}: selected split counts differ from 40k/5k/5k")

max_closure = max(abs(row["closure_residual"]) for row in job_records)


# Paired and cross-layer summaries.
cross_layer_rows = []
paired_rows = []
convergence_rows = []
decomposition_rows = []
sensitivity_rows = []

for layers in EXPECTED_LAYERS:
    by_label = {
        label: sorted(
            [
                row
                for row in job_records
                if row["layers"] == layers and row["label"] == label
            ],
            key=lambda row: row["seed"],
        )
        for label in EXPECTED_LABELS
    }
    legacy = by_label[LEGACY]
    corrected = by_label[CORRECTED]
    if [row["seed"] for row in legacy] != [row["seed"] for row in corrected]:
        raise RuntimeError(f"N={layers}: seeds are not paired")

    legacy_corrected = np.array(
        [row["test_rmse_vs_corrected_target"] for row in legacy]
    )
    corrected_corrected = np.array(
        [row["test_rmse_vs_corrected_target"] for row in corrected]
    )
    reductions = 100 * (legacy_corrected - corrected_corrected) / legacy_corrected
    differences = legacy_corrected - corrected_corrected
    paired_t = stats.ttest_rel(legacy_corrected, corrected_corrected)
    diff_sd = float(np.std(differences, ddof=1))
    effect_dz = float(np.mean(differences) / diff_sd) if diff_sd else math.inf

    for legacy_row, corrected_row, reduction, difference in zip(
        legacy, corrected, reductions, differences
    ):
        paired_rows.append(
            {
                "layers": layers,
                "seed": legacy_row["seed"],
                "legacy_rmse_vs_corrected": legacy_row[
                    "test_rmse_vs_corrected_target"
                ],
                "corrected_rmse_vs_corrected": corrected_row[
                    "test_rmse_vs_corrected_target"
                ],
                "paired_difference": float(difference),
                "physics_error_reduction_percent": float(reduction),
            }
        )

    cross_row = {
        "layers": layers,
        **flatten_stats(
            "legacy_own_label_rmse",
            [row["test_rmse_vs_training_label"] for row in legacy],
        ),
        **flatten_stats(
            "legacy_rmse_vs_corrected",
            [row["test_rmse_vs_corrected_target"] for row in legacy],
        ),
        **flatten_stats(
            "corrected_rmse_vs_corrected",
            [row["test_rmse_vs_corrected_target"] for row in corrected],
        ),
        **flatten_stats(
            "label_definition_rmse",
            [row["label_definition_rmse_vs_corrected_target"] for row in legacy],
        ),
        **flatten_stats("physics_error_reduction_percent", reductions),
        **flatten_stats("paired_rmse_difference", differences),
        **flatten_stats(
            "legacy_integrated_rmse_vs_corrected",
            [row["integrated_rmse_vs_corrected_target"] for row in legacy],
        ),
        **flatten_stats(
            "corrected_integrated_rmse_vs_corrected",
            [row["integrated_rmse_vs_corrected_target"] for row in corrected],
        ),
        "paired_t_statistic": float(paired_t.statistic),
        "paired_t_pvalue_two_sided": float(paired_t.pvalue),
        "paired_effect_size_dz": effect_dz,
        "all_five_pairs_favor_corrected": bool(np.all(differences > 0)),
    }
    cross_layer_rows.append(cross_row)

    for label, rows in by_label.items():
        convergence_rows.append(
            {
                "layers": layers,
                "label": label,
                "label_short": LABEL_SHORT[label],
                "jobs": len(rows),
                "early_stop_count": sum(row["early_stopped"] for row in rows),
                "epoch_cap_count": sum(row["hit_epoch_cap"] for row in rows),
                "practical_plateau_count": sum(
                    row["practical_plateau"] for row in rows
                ),
                **flatten_stats(
                    "epochs_completed", [row["epochs_completed"] for row in rows]
                ),
                **flatten_stats("best_epoch", [row["best_epoch"] for row in rows]),
                **flatten_stats(
                    "tail20_validation_gain_fraction",
                    [row["tail20_validation_gain_fraction"] for row in rows],
                ),
                **flatten_stats(
                    "best_validation_normalized_mse",
                    [row["best_validation_normalized_mse"] for row in rows],
                ),
            }
        )

        for component in (
            "surrogate_mse",
            "label_definition_mse",
            "cross_term",
            "total_corrected_mse",
        ):
            component_values = [row[component] for row in rows]
            decomposition_rows.append(
                {
                    "layers": layers,
                    "label": label,
                    "label_short": LABEL_SHORT[label],
                    "component": component,
                    **stat(component_values),
                }
            )

        sensitivity_rows.append(
            {
                "layers": layers,
                "label": label,
                "label_short": LABEL_SHORT[label],
                **flatten_stats(
                    "magnitude_ratio_vs_corrected",
                    [row["last_layer_magnitude_ratio_vs_corrected"] for row in rows],
                ),
                **flatten_stats(
                    "normalized_error_vs_corrected",
                    [row["last_layer_normalized_error_vs_corrected"] for row in rows],
                ),
                **flatten_stats(
                    "sensitivity_cosine",
                    [row["last_layer_sensitivity_cosine"] for row in rows],
                ),
                **flatten_stats(
                    "permutation_delta_mse",
                    [row["last_layer_permutation_delta_mse"] for row in rows],
                ),
                **flatten_stats(
                    "permutation_rank",
                    [row["last_layer_permutation_rank"] for row in rows],
                ),
                **flatten_stats(
                    "permutation_percentile",
                    [row["last_layer_permutation_percentile"] for row in rows],
                ),
            }
        )


# Aggregate spectral curves and permutation profiles.
spectral_grouped = defaultdict(list)
for row in spectral_records:
    spectral_grouped[(row["layers"], row["label"], row["wavelength_nm"])].append(
        row["rmse_vs_corrected_target"]
    )
spectral_summary_rows = []
for (layers, label, wavelength), values in sorted(spectral_grouped.items()):
    summary = stat(values)
    spectral_summary_rows.append(
        {
            "layers": layers,
            "label": label,
            "label_short": LABEL_SHORT[label],
            "wavelength_nm": wavelength,
            "rmse_vs_corrected_mean": summary["mean"],
            "rmse_vs_corrected_sd": summary["sd"],
        }
    )

spectral_peak_rows = []
for layers in EXPECTED_LAYERS:
    for label in EXPECTED_LABELS:
        rows = [
            row
            for row in spectral_summary_rows
            if row["layers"] == layers and row["label"] == label
        ]
        peak = max(rows, key=lambda row: row["rmse_vs_corrected_mean"])
        spectral_peak_rows.append(
            {
                "layers": layers,
                "label": label,
                "label_short": LABEL_SHORT[label],
                "peak_wavelength_nm": peak["wavelength_nm"],
                "peak_rmse_vs_corrected_mean": peak["rmse_vs_corrected_mean"],
                "minimum_rmse_vs_corrected_mean": min(
                    row["rmse_vs_corrected_mean"] for row in rows
                ),
            }
        )

permutation_grouped = defaultdict(list)
for row in permutation_records:
    permutation_grouped[
        (row["layers"], row["label"], row["layer_from_incident_side"])
    ].append(row["analysis_delta_mse"])
permutation_summary_rows = []
for (layers, label, layer_index), values in sorted(permutation_grouped.items()):
    summary = stat(values)
    permutation_summary_rows.append(
        {
            "layers": layers,
            "label": label,
            "label_short": LABEL_SHORT[label],
            "layer_from_incident_side": layer_index,
            "delta_mse_mean": summary["mean"],
            "delta_mse_sd": summary["sd"],
        }
    )


# Trend checks on layer-level means.
layer_array = np.array(EXPECTED_LAYERS, dtype=float)
corrected_means = np.array(
    [row["corrected_rmse_vs_corrected_mean"] for row in cross_layer_rows]
)
legacy_means = np.array(
    [row["legacy_rmse_vs_corrected_mean"] for row in cross_layer_rows]
)
floor_means = np.array([row["label_definition_rmse_mean"] for row in cross_layer_rows])
reduction_means = np.array(
    [row["physics_error_reduction_percent_mean"] for row in cross_layer_rows]
)
trend_results = {
    "corrected_rmse_vs_layers_spearman": {
        "rho": float(stats.spearmanr(layer_array, corrected_means).statistic),
        "pvalue": float(stats.spearmanr(layer_array, corrected_means).pvalue),
    },
    "legacy_rmse_vs_layers_spearman": {
        "rho": float(stats.spearmanr(layer_array, legacy_means).statistic),
        "pvalue": float(stats.spearmanr(layer_array, legacy_means).pvalue),
    },
    "label_floor_vs_layers_spearman": {
        "rho": float(stats.spearmanr(layer_array, floor_means).statistic),
        "pvalue": float(stats.spearmanr(layer_array, floor_means).pvalue),
    },
    "error_reduction_vs_layers_spearman": {
        "rho": float(stats.spearmanr(layer_array, reduction_means).statistic),
        "pvalue": float(stats.spearmanr(layer_array, reduction_means).pvalue),
    },
}


# Save auditable tables.
write_csv(OUTPUT_ROOT / "job_level_metrics.csv", job_records)
write_csv(OUTPUT_ROOT / "cross_layer_summary.csv", cross_layer_rows)
write_csv(OUTPUT_ROOT / "paired_seed_comparisons.csv", paired_rows)
write_csv(OUTPUT_ROOT / "convergence_summary.csv", convergence_rows)
write_csv(OUTPUT_ROOT / "error_decomposition_summary.csv", decomposition_rows)
write_csv(OUTPUT_ROOT / "last_layer_sensitivity_summary.csv", sensitivity_rows)
write_csv(OUTPUT_ROOT / "spectral_rmse_summary.csv", spectral_summary_rows)
write_csv(OUTPUT_ROOT / "spectral_peak_summary.csv", spectral_peak_rows)
write_csv(OUTPUT_ROOT / "permutation_importance_summary.csv", permutation_summary_rows)


# Publication figures.
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


def save_figure(fig, stem):
    fig.savefig(FIGURE_ROOT / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIGURE_ROOT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def means_sds(prefix):
    return (
        np.array([row[f"{prefix}_mean"] for row in cross_layer_rows]),
        np.array([row[f"{prefix}_sd"] for row in cross_layer_rows]),
    )


legacy_rmse, legacy_rmse_sd = means_sds("legacy_rmse_vs_corrected")
corrected_rmse, corrected_rmse_sd = means_sds("corrected_rmse_vs_corrected")
floor_rmse, floor_rmse_sd = means_sds("label_definition_rmse")
reductions, reductions_sd = means_sds("physics_error_reduction_percent")
legacy_integrated, legacy_integrated_sd = means_sds(
    "legacy_integrated_rmse_vs_corrected"
)
corrected_integrated, corrected_integrated_sd = means_sds(
    "corrected_integrated_rmse_vs_corrected"
)

fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.5))
axes[0].errorbar(
    layer_array,
    legacy_rmse,
    yerr=legacy_rmse_sd,
    marker="o",
    color=COLOR_LEGACY,
    capsize=3,
    label="Legacy model vs corrected physics",
)
axes[0].errorbar(
    layer_array,
    corrected_rmse,
    yerr=corrected_rmse_sd,
    marker="o",
    color=COLOR_CORRECTED,
    capsize=3,
    label="Corrected-label model",
)
axes[0].plot(
    layer_array,
    floor_rmse,
    marker="s",
    linestyle="--",
    color=COLOR_FLOOR,
    label="Label-definition floor",
)
axes[0].set_yscale("log")
axes[0].set_xlabel("Number of layers")
axes[0].set_ylabel("Test RMSE vs corrected physics")
axes[0].set_title("(a) Physics-referenced error")
axes[0].legend(frameon=False)

axes[1].errorbar(
    layer_array,
    reductions,
    yerr=reductions_sd,
    marker="o",
    color=COLOR_GREEN,
    capsize=3,
)
axes[1].set_ylim(0, 102)
axes[1].set_xlabel("Number of layers")
axes[1].set_ylabel("Physics-error reduction (%)")
axes[1].set_title("(b) Benefit of corrected labels")

axes[2].errorbar(
    layer_array,
    legacy_integrated,
    yerr=legacy_integrated_sd,
    marker="o",
    color=COLOR_LEGACY,
    capsize=3,
    label="Legacy model",
)
axes[2].errorbar(
    layer_array,
    corrected_integrated,
    yerr=corrected_integrated_sd,
    marker="o",
    color=COLOR_CORRECTED,
    capsize=3,
    label="Corrected-label model",
)
axes[2].set_yscale("log")
axes[2].set_xlabel("Number of layers")
axes[2].set_ylabel("Integrated-transmission RMSE")
axes[2].set_title("(c) Integrated spectral error")
axes[2].legend(frameon=False)
for axis in axes:
    axis.set_xticks(EXPECTED_LAYERS)
    axis.grid(alpha=0.25)
fig.suptitle("Corrected targets prevent label error from dominating surrogate predictions", y=1.02)
fig.tight_layout()
save_figure(fig, "figure1_cross_layer_performance")


legacy_components = {
    component: np.array(
        [
            next(
                row["mean"]
                for row in decomposition_rows
                if row["layers"] == layers
                and row["label"] == LEGACY
                and row["component"] == component
            )
            for layers in EXPECTED_LAYERS
        ]
    )
    for component in (
        "surrogate_mse",
        "label_definition_mse",
        "cross_term",
        "total_corrected_mse",
    )
}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
component_style = {
    "surrogate_mse": ("Surrogate MSE", COLOR_CORRECTED, "o"),
    "label_definition_mse": ("Label-definition MSE", COLOR_LEGACY, "s"),
    "cross_term": ("Cross term", COLOR_GREEN, "^"),
    "total_corrected_mse": ("Total corrected MSE", COLOR_PURPLE, "D"),
}
for component, values in legacy_components.items():
    label_text, color, marker = component_style[component]
    axes[0].plot(layer_array, values, marker=marker, color=color, label=label_text)
axes[0].axhline(0, color="black", linewidth=0.7)
axes[0].set_yscale("symlog", linthresh=1e-5)
axes[0].set_xlabel("Number of layers")
axes[0].set_ylabel("MSE component")
axes[0].set_title("(a) Signed legacy-error decomposition")
axes[0].legend(frameon=False)
axes[0].grid(alpha=0.25)

total = legacy_components["total_corrected_mse"]
width = 0.24
x = np.arange(len(EXPECTED_LAYERS))
axes[1].bar(
    x - width,
    100 * legacy_components["label_definition_mse"] / total,
    width,
    color=COLOR_LEGACY,
    label="Label definition",
)
axes[1].bar(
    x,
    100 * legacy_components["surrogate_mse"] / total,
    width,
    color=COLOR_CORRECTED,
    label="Surrogate",
)
axes[1].bar(
    x + width,
    100 * legacy_components["cross_term"] / total,
    width,
    color=COLOR_GREEN,
    label="Cross term",
)
axes[1].axhline(0, color="black", linewidth=0.7)
axes[1].set_xticks(x, EXPECTED_LAYERS)
axes[1].set_xlabel("Number of layers")
axes[1].set_ylabel("Component / total corrected MSE (%)")
axes[1].set_title("(b) Relative decomposition")
axes[1].legend(frameon=False)
axes[1].grid(axis="y", alpha=0.25)
fig.suptitle("Legacy-model physics error is set primarily by the label definition", y=1.02)
fig.tight_layout()
save_figure(fig, "figure2_error_decomposition")


def sensitivity_series(label, prefix):
    rows = [row for row in sensitivity_rows if row["label"] == label]
    return (
        np.array([row[f"{prefix}_mean"] for row in rows]),
        np.array([row[f"{prefix}_sd"] for row in rows]),
    )


fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
for label, color, display in (
    (LEGACY, COLOR_LEGACY, "Legacy model"),
    (CORRECTED, COLOR_CORRECTED, "Corrected-label model"),
):
    magnitude, magnitude_sd = sensitivity_series(label, "magnitude_ratio_vs_corrected")
    cosine, cosine_sd = sensitivity_series(label, "sensitivity_cosine")
    norm_error, norm_error_sd = sensitivity_series(label, "normalized_error_vs_corrected")
    axes[0].errorbar(
        layer_array,
        100 * magnitude,
        yerr=100 * magnitude_sd,
        marker="o",
        color=color,
        capsize=3,
        label=display,
    )
    axes[1].errorbar(
        layer_array,
        cosine,
        yerr=cosine_sd,
        marker="o",
        color=color,
        capsize=3,
        label=display,
    )
    axes[2].errorbar(
        layer_array,
        100 * norm_error,
        yerr=100 * norm_error_sd,
        marker="o",
        color=color,
        capsize=3,
        label=display,
    )
axes[0].axhline(100, color=COLOR_FLOOR, linestyle="--", linewidth=1)
axes[0].set_ylabel("Predicted / true RMS change (%)")
axes[0].set_title("(a) Sensitivity magnitude")
axes[1].axhline(1, color=COLOR_FLOOR, linestyle="--", linewidth=1)
axes[1].set_ylim(-0.08, 1.08)
axes[1].set_ylabel("Change-vector cosine similarity")
axes[1].set_title("(b) Sensitivity direction")
axes[2].set_ylabel("Change error / true RMS change (%)")
axes[2].set_title("(c) Samplewise change error")
for axis in axes:
    axis.set_xlabel("Number of layers")
    axis.set_xticks(EXPECTED_LAYERS)
    axis.grid(alpha=0.25)
axes[0].legend(frameon=False)
fig.suptitle("Corrected labels restore the final-layer response hidden by legacy labels", y=1.02)
fig.tight_layout()
save_figure(fig, "figure3_final_layer_sensitivity")


wavelengths = sorted({row["wavelength_nm"] for row in spectral_summary_rows})
spectral_matrices = {}
for label in EXPECTED_LABELS:
    matrix = np.empty((len(EXPECTED_LAYERS), len(wavelengths)), dtype=float)
    for i, layers in enumerate(EXPECTED_LAYERS):
        lookup = {
            row["wavelength_nm"]: row["rmse_vs_corrected_mean"]
            for row in spectral_summary_rows
            if row["layers"] == layers and row["label"] == label
        }
        matrix[i] = [lookup[wavelength] for wavelength in wavelengths]
    spectral_matrices[label] = matrix
all_spectral = np.concatenate([matrix.ravel() for matrix in spectral_matrices.values()])
vmin = max(1e-4, float(np.min(all_spectral[all_spectral > 0])))
vmax = float(np.max(all_spectral))
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
for axis, label, title in zip(
    axes,
    EXPECTED_LABELS,
    ("(a) Legacy model vs corrected physics", "(b) Corrected-label model"),
):
    image = axis.imshow(
        spectral_matrices[label],
        aspect="auto",
        origin="lower",
        extent=[wavelengths[0], wavelengths[-1], -0.5, len(EXPECTED_LAYERS) - 0.5],
        cmap="viridis",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    axis.set_yticks(np.arange(len(EXPECTED_LAYERS)), EXPECTED_LAYERS)
    axis.set_xlabel("Wavelength (nm)")
    axis.set_title(title)
axes[0].set_ylabel("Number of layers")
colorbar = fig.colorbar(image, ax=axes, pad=0.02, fraction=0.045)
colorbar.set_label("Spectral RMSE vs corrected physics")
fig.suptitle("Spectral localization of physics-referenced surrogate error", y=1.02)
fig.subplots_adjust(left=0.08, right=0.91, bottom=0.17, top=0.84, wspace=0.12)
save_figure(fig, "figure4_spectral_error_heatmaps")


fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
for label, color, display, offset in (
    (LEGACY, COLOR_LEGACY, "Legacy model", -0.08),
    (CORRECTED, COLOR_CORRECTED, "Corrected-label model", 0.08),
):
    for layers in EXPECTED_LAYERS:
        rows = [
            row
            for row in job_records
            if row["layers"] == layers and row["label"] == label
        ]
        axes[0].scatter(
            np.full(len(rows), layers + offset),
            [row["best_epoch"] for row in rows],
            color=color,
            s=18,
            alpha=0.8,
        )
        axes[1].scatter(
            np.full(len(rows), layers + offset),
            [100 * row["tail20_validation_gain_fraction"] for row in rows],
            color=color,
            s=18,
            alpha=0.8,
        )
axes[0].axhline(400, color=COLOR_FLOOR, linestyle="--", linewidth=1)
axes[0].set_ylabel("Best validation epoch")
axes[0].set_title("(a) Selected checkpoints")
axes[1].axhline(1, color=COLOR_FLOOR, linestyle="--", linewidth=1, label="1% plateau gate")
axes[1].set_ylabel("Final-20-epoch validation gain (%)")
axes[1].set_title("(b) Residual late improvement")
maximum_tail_gain = 100 * max(
    row["tail20_validation_gain_fraction"] for row in job_records
)
axes[1].set_ylim(-0.5, maximum_tail_gain * 1.12)
for axis in axes:
    axis.set_xlabel("Number of layers")
    axis.set_xticks(EXPECTED_LAYERS)
    axis.grid(alpha=0.25)
axes[0].scatter([], [], color=COLOR_LEGACY, label="Legacy model")
axes[0].scatter([], [], color=COLOR_CORRECTED, label="Corrected-label model")
axes[0].legend(frameon=False)
axes[1].legend(frameon=False)
fig.suptitle("Convergence audit for the fixed 5×400 surrogate protocol", y=1.02)
fig.tight_layout()
save_figure(fig, "figureS1_convergence_audit")


fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
for axis, label, title in zip(
    axes,
    EXPECTED_LABELS,
    ("(a) Legacy-label permutation importance", "(b) Corrected-label permutation importance"),
):
    matrix = np.full((len(EXPECTED_LAYERS), max(EXPECTED_LAYERS)), np.nan)
    for i, layers in enumerate(EXPECTED_LAYERS):
        rows = [
            row
            for row in permutation_summary_rows
            if row["layers"] == layers and row["label"] == label
        ]
        for row in rows:
            matrix[i, row["layer_from_incident_side"] - 1] = row["delta_mse_mean"]
    if label == LEGACY:
        max_abs = max(abs(float(np.nanmin(matrix))), abs(float(np.nanmax(matrix))), 1e-10)
        norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
        cmap = "coolwarm"
    else:
        norm = None
        cmap = "viridis"
    im = axis.imshow(matrix, aspect="auto", origin="lower", cmap=cmap, norm=norm)
    axis.set_yticks(np.arange(len(EXPECTED_LAYERS)), EXPECTED_LAYERS)
    axis.set_xticks(np.arange(0, 20, 2), np.arange(1, 21, 2))
    axis.set_xlabel("Layer index from incident side")
    axis.set_title(title)
    cb = fig.colorbar(im, ax=axis, pad=0.02, fraction=0.046)
    cb.set_label("Permutation ΔMSE")
axes[0].set_ylabel("Number of layers")
fig.suptitle("Layer-resolved permutation importance", y=1.02)
fig.tight_layout()
save_figure(fig, "figureS2_permutation_importance")


plateau_count = sum(row["practical_plateau"] for row in job_records)
all_pairs_favor = all(row["paired_difference"] > 0 for row in paired_rows)
legacy_floor_relative_gap = [
    100
    * (
        row["legacy_rmse_vs_corrected_mean"] - row["label_definition_rmse_mean"]
    )
    / row["label_definition_rmse_mean"]
    for row in cross_layer_rows
]

input_record = {"matrix_root": str(INPUT_ROOT.resolve())}
if INPUT_ARCHIVE is not None:
    if not INPUT_ARCHIVE.is_file():
        raise FileNotFoundError(
            f"TMM_SURROGATE_INPUT_ARCHIVE does not exist: {INPUT_ARCHIVE}"
        )
    input_record["archive"] = INPUT_ARCHIVE.name
    input_record["archive_sha256"] = sha256(INPUT_ARCHIVE)

report = {
    "input": input_record,
    "audit": {
        "expected_jobs": 70,
        "parsed_jobs": len(job_records),
        "manifest_complete_jobs": sum(
            job["status"] == "complete" for job in manifest["jobs"]
        ),
        "log_findings": log_findings,
        "audit_issues": audit_issues,
        "max_abs_mse_closure_residual": max_closure,
        "practical_plateau_jobs": plateau_count,
        "practical_plateau_fraction": plateau_count / len(job_records),
        "provenance_unique_counts_by_layer": {
            str(layers): {
                key: len(values) for key, values in fields.items()
            }
            for layers, fields in provenance.items()
        },
    },
    "headline": {
        "all_35_seed_layer_pairs_favor_corrected_labels": all_pairs_favor,
        "physics_error_reduction_percent_range_across_layers": [
            float(np.min(reduction_means)),
            float(np.max(reduction_means)),
        ],
        "legacy_rmse_relative_to_label_floor_percent_range": [
            float(np.min(legacy_floor_relative_gap)),
            float(np.max(legacy_floor_relative_gap)),
        ],
    },
    "trend_results": trend_results,
    "cross_layer_summary": cross_layer_rows,
}
(OUTPUT_ROOT / "final_analysis_report.json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8"
)


def fmt_pm(avg, sd, digits=4):
    return f"{avg:.{digits}f} ± {sd:.{digits}f}"


summary_lines = [
    "# Final surrogate-matrix analysis",
    "",
    "## Audit result",
    "",
    f"- Jobs parsed: {len(job_records)}/70.",
    f"- Log warnings or tracebacks: {len(log_findings)}.",
    f"- Maximum absolute MSE-decomposition closure residual: {max_closure:.3e}.",
    f"- Practical plateau criterion passed by {plateau_count}/70 jobs.",
    "- Within every layer count, the corrected target, design, split, selected indices, software version, GPU model, and controlled protocol are identical across labels and seeds.",
    "",
    "## Cross-layer results",
    "",
    "| Layers | Legacy RMSE vs corrected | Corrected RMSE | Label floor | Error reduction |",
    "|---:|---:|---:|---:|---:|",
]
for row in cross_layer_rows:
    summary_lines.append(
        "| {layers} | {legacy} | {corrected} | {floor} | {reduction} |".format(
            layers=row["layers"],
            legacy=fmt_pm(
                row["legacy_rmse_vs_corrected_mean"],
                row["legacy_rmse_vs_corrected_sd"],
            ),
            corrected=fmt_pm(
                row["corrected_rmse_vs_corrected_mean"],
                row["corrected_rmse_vs_corrected_sd"],
            ),
            floor=f"{row['label_definition_rmse_mean']:.4f}",
            reduction=f"{row['physics_error_reduction_percent_mean']:.2f}% ± {row['physics_error_reduction_percent_sd']:.2f}%",
        )
    )
summary_lines += [
    "",
    "Every one of the 35 paired seed-by-layer comparisons favors the corrected labels. The legacy model's corrected-physics error remains close to the label-definition floor even though it fits its own labels accurately.",
    "",
    "## Interpretation limits",
    "",
    "- Final-layer RMS sensitivity magnitude recovery is not the same as exact samplewise sensitivity recovery. Report magnitude ratio, cosine similarity, and normalized change error together.",
    "- The increase of corrected-model RMSE with layer count is evidence of greater surrogate difficulty under this fixed architecture and training protocol. It is not, by itself, proof of intrinsic physical dimensionality.",
    "- The validation is internal to the corrected transfer-matrix formulation and its physical consistency checks. Without independent full-wave simulations or experiments, do not claim independent FDTD or experimental validation.",
    "- The five training seeds quantify optimization variability for fixed datasets and splits; they do not represent independently generated physical datasets.",
    "",
    "## Files",
    "",
    "Tables are stored as CSV files, exact audit results as JSON, and all figures as both 300-dpi PNG and vector PDF.",
]
(OUTPUT_ROOT / "README.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

if audit_issues or log_findings:
    raise RuntimeError(
        f"Strict audit failed: issues={audit_issues}, log_findings={log_findings}"
    )

print(
    json.dumps(
        {
            "output": str(OUTPUT_ROOT),
            "jobs": len(job_records),
            "plateau_jobs": plateau_count,
            "all_pairs_favor_corrected": all_pairs_favor,
            "max_closure": max_closure,
            "cross_layer": cross_layer_rows,
            "trend_results": trend_results,
        },
        indent=2,
    )
)
