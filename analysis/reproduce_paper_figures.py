#!/usr/bin/env python3
"""Regenerate paper figures from the compact, tracked result tables."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LAYERS = [8, 10, 12, 14, 16, 18, 20]
LEGACY = "stage0_legacy_amplitude"
CORRECTED = "stage5_corrected_dispersive_power"
COLORS = {
    "legacy": "#D55E00",
    "corrected": "#0072B2",
    "floor": "#666666",
    "green": "#009E73",
    "purple": "#7A5195",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def save_figure(
    figure: plt.Figure,
    output: Path,
    name: str,
    formats: list[str],
    dpi: int,
) -> None:
    for suffix in formats:
        options = {"bbox_inches": "tight"}
        if suffix == "png":
            options["dpi"] = dpi
        figure.savefig(output / f"{name}.{suffix}", **options)
    plt.close(figure)


def errorbar(
    axis: plt.Axes,
    rows: list[dict[str, str]],
    prefix: str,
    label: str,
    color: str,
) -> None:
    rows = sorted(rows, key=lambda row: int(row["layers"]))
    x = np.asarray([int(row["layers"]) for row in rows])
    y = np.asarray([as_float(row, f"{prefix}_mean") for row in rows])
    low = np.asarray([as_float(row, f"{prefix}_ci95_low") for row in rows])
    high = np.asarray([as_float(row, f"{prefix}_ci95_high") for row in rows])
    axis.errorbar(
        x,
        y,
        yerr=np.vstack([y - low, high - y]),
        marker="o",
        capsize=3,
        linewidth=1.7,
        label=label,
        color=color,
    )


def figure_surrogate_performance(
    root: Path, output: Path, formats: list[str], dpi: int
) -> None:
    rows = read_csv(root / "surrogate_study" / "cross_layer_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    errorbar(
        axes[0], rows, "legacy_rmse_vs_corrected", "Legacy-label model", COLORS["legacy"]
    )
    errorbar(
        axes[0], rows, "corrected_rmse_vs_corrected", "Corrected-label model", COLORS["corrected"]
    )
    x = np.asarray([int(row["layers"]) for row in rows])
    floor = np.asarray([as_float(row, "label_definition_rmse_mean") for row in rows])
    axes[0].plot(x, floor, "--", color=COLORS["floor"], label="Legacy-label floor")
    axes[0].set_xlabel("Number of layers")
    axes[0].set_ylabel("Test RMSE versus corrected TMM")
    axes[0].legend(frameon=False)

    reduction = np.asarray(
        [as_float(row, "physics_error_reduction_percent_mean") for row in rows]
    )
    reduction_low = np.asarray(
        [as_float(row, "physics_error_reduction_percent_ci95_low") for row in rows]
    )
    reduction_high = np.asarray(
        [as_float(row, "physics_error_reduction_percent_ci95_high") for row in rows]
    )
    axes[1].errorbar(
        x,
        reduction,
        yerr=np.vstack([reduction - reduction_low, reduction_high - reduction]),
        marker="o",
        capsize=3,
        color=COLORS["green"],
    )
    axes[1].set_xlabel("Number of layers")
    axes[1].set_ylabel("Corrected-physics error reduction (%)")
    axes[1].set_ylim(0, 105)
    axes[0].text(-0.14, 1.04, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.14, 1.04, "(b)", transform=axes[1].transAxes, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, output, "figure1_cross_layer_performance", formats, dpi)


def figure_error_decomposition(
    root: Path, output: Path, formats: list[str], dpi: int
) -> None:
    rows = read_csv(
        root / "surrogate_study" / "error_decomposition_summary.csv"
    )
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharex=True, sharey=True)
    components = [
        ("surrogate_mse", "Surrogate MSE", COLORS["corrected"]),
        ("label_definition_mse", "Label-definition MSE", COLORS["legacy"]),
        ("cross_term", "Signed cross term", COLORS["purple"]),
        ("total_corrected_mse", "Total corrected-target MSE", COLORS["green"]),
    ]
    for axis, label, title in zip(
        axes,
        [LEGACY, CORRECTED],
        ["Legacy-amplitude labels", "Corrected-power labels"],
    ):
        selected = [row for row in rows if row["label"] == label]
        by_component = defaultdict(list)
        for row in selected:
            by_component[row["component"]].append(row)
        for component, display, color in components:
            values = sorted(
                by_component.get(component, []), key=lambda row: int(row["layers"])
            )
            if not values:
                continue
            axis.plot(
                [int(row["layers"]) for row in values],
                [as_float(row, "mean") for row in values],
                marker="o",
                label=display,
                color=color,
            )
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_yscale("symlog", linthresh=1e-6)
        axis.set_xlabel("Number of layers")
        axis.set_title(title)
    axes[0].set_ylabel("MSE contribution")
    axes[1].legend(frameon=False, fontsize=8)
    axes[0].text(-0.14, 1.04, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.14, 1.04, "(b)", transform=axes[1].transAxes, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, output, "figure2_error_decomposition", formats, dpi)


def figure_last_layer_sensitivity(
    root: Path, output: Path, formats: list[str], dpi: int
) -> None:
    rows = read_csv(
        root / "surrogate_study" / "last_layer_sensitivity_summary.csv"
    )
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    quantities = [
        ("magnitude_ratio_vs_corrected", "RMS magnitude ratio"),
        ("sensitivity_cosine", "Sensitivity cosine"),
        ("normalized_error_vs_corrected", "Normalized change error"),
    ]
    for axis, (prefix, ylabel) in zip(axes, quantities):
        for label, display, color in [
            (LEGACY, "Legacy-label model", COLORS["legacy"]),
            (CORRECTED, "Corrected-label model", COLORS["corrected"]),
        ]:
            selected = [row for row in rows if row["label"] == label]
            errorbar(axis, selected, prefix, display, color)
        axis.set_xlabel("Number of layers")
        axis.set_ylabel(ylabel)
    axes[0].axhline(1, color="black", linewidth=0.7, linestyle="--")
    axes[1].axhline(1, color="black", linewidth=0.7, linestyle="--")
    axes[2].axhline(0, color="black", linewidth=0.7, linestyle="--")
    axes[0].legend(frameon=False, fontsize=8)
    for index, axis in enumerate(axes):
        axis.text(
            -0.16,
            1.04,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            fontweight="bold",
        )
    figure.tight_layout()
    save_figure(figure, output, "figure3_final_layer_sensitivity", formats, dpi)


def figure_spectral_heatmaps(
    root: Path, output: Path, formats: list[str], dpi: int
) -> None:
    rows = read_csv(root / "surrogate_study" / "spectral_rmse_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), sharey=True)
    for axis, label, title in zip(
        axes,
        [LEGACY, CORRECTED],
        ["Legacy-label model", "Corrected-label model"],
    ):
        selected = [row for row in rows if row["label"] == label]
        wavelengths = sorted({float(row["wavelength_nm"]) for row in selected})
        lookup = {
            (int(row["layers"]), float(row["wavelength_nm"])): as_float(
                row, "rmse_vs_corrected_mean"
            )
            for row in selected
        }
        matrix = np.asarray(
            [[lookup[(layers, wavelength)] for wavelength in wavelengths] for layers in LAYERS]
        )
        image = axis.imshow(
            matrix,
            aspect="auto",
            origin="lower",
            extent=[wavelengths[0], wavelengths[-1], LAYERS[0] - 1, LAYERS[-1] + 1],
            cmap="viridis",
        )
        axis.set_xlabel("Wavelength (nm)")
        axis.set_title(title)
        colorbar = figure.colorbar(image, ax=axis, pad=0.02)
        colorbar.set_label("RMSE versus corrected TMM")
    axes[0].set_ylabel("Number of layers")
    axes[0].set_yticks(LAYERS)
    axes[0].text(-0.14, 1.04, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.14, 1.04, "(b)", transform=axes[1].transAxes, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, output, "figure4_spectral_error_heatmaps", formats, dpi)


def figure_convergence(
    root: Path, output: Path, formats: list[str], dpi: int
) -> None:
    rows = read_csv(root / "surrogate_study" / "convergence_summary.csv")
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for label, display, color in [
        (LEGACY, "Legacy-label model", COLORS["legacy"]),
        (CORRECTED, "Corrected-label model", COLORS["corrected"]),
    ]:
        selected = [row for row in rows if row["label"] == label]
        errorbar(axes[0], selected, "epochs_completed", display, color)
        errorbar(axes[1], selected, "best_validation_normalized_mse", display, color)
    axes[0].set_xlabel("Number of layers")
    axes[0].set_ylabel("Completed epochs")
    axes[1].set_xlabel("Number of layers")
    axes[1].set_ylabel("Best normalized validation MSE")
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False)
    axes[0].text(-0.14, 1.04, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.14, 1.04, "(b)", transform=axes[1].transAxes, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, output, "figureS1_convergence_audit", formats, dpi)


def figure_permutation(
    root: Path, output: Path, formats: list[str], dpi: int
) -> None:
    rows = read_csv(
        root / "surrogate_study" / "permutation_importance_summary.csv"
    )
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), sharey=True)
    for axis, label, title in zip(
        axes,
        [LEGACY, CORRECTED],
        ["Legacy-label model", "Corrected-label model"],
    ):
        matrix = np.full((len(LAYERS), max(LAYERS)), np.nan)
        for row in rows:
            if row["label"] != label:
                continue
            i = LAYERS.index(int(row["layers"]))
            j = int(row["layer_from_incident_side"]) - 1
            matrix[i, j] = as_float(row, "delta_mse_mean")
        finite = matrix[np.isfinite(matrix)]
        vmax = max(float(np.max(np.abs(finite))), 1e-12)
        image = axis.imshow(
            matrix,
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
        )
        axis.set_xlabel("Layer index from incident side")
        axis.set_title(title)
        axis.set_xticks(np.arange(1, 20, 2), np.arange(2, 21, 2))
        colorbar = figure.colorbar(image, ax=axis, pad=0.02)
        colorbar.set_label("Permutation delta MSE")
    axes[0].set_ylabel("Number of layers")
    axes[0].set_yticks(np.arange(len(LAYERS)), LAYERS)
    axes[0].text(-0.14, 1.04, "(a)", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.14, 1.04, "(b)", transform=axes[1].transAxes, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, output, "figureS2_permutation_importance", formats, dpi)


def figure_physics_decomposition(
    root: Path, output: Path, formats: list[str], dpi: int
) -> None:
    rows = read_csv(
        root / "physics_decomposition" / "cross_layer_metric_summary.csv"
    )
    labels = {
        "amplitude_to_squared_amplitude": "Amplitude to squared amplitude",
        "exit_flux_normalization": "Exit-flux normalization",
        "finite_last_layer_and_air_exit": "Finite last layer and air exit",
        "correct_SiO2_constant_index": "Corrected constant SiO2 index",
        "material_dispersion": "Material dispersion",
        "legacy_amplitude_to_final_dispersive_power": "Legacy amplitude to final power",
        "legacy_flux_power_to_final_dispersive_power": "Legacy flux power to final power",
        "legacy_last_layer_effect": "Legacy model",
        "corrected_last_layer_effect": "Corrected finite stack",
    }
    specifications = [
        (
            "incremental",
            "figure_incremental_corrections_vs_layers",
            "Mean spectral RMSE",
        ),
        (
            "cumulative",
            "figure_cumulative_error_vs_layers",
            "Mean spectral RMSE",
        ),
        (
            "last_layer",
            "figure_last_layer_sensitivity_vs_layers",
            "Mean RMSE after +1 nm final-layer perturbation",
        ),
    ]
    palette = plt.get_cmap("tab10")
    for group, name, ylabel in specifications:
        figure, axis = plt.subplots(figsize=(6.8, 4.5))
        selected = [row for row in rows if row["group"] == group]
        for index, metric in enumerate(sorted({row["metric"] for row in selected})):
            values = sorted(
                [row for row in selected if row["metric"] == metric],
                key=lambda row: int(row["layers"]),
            )
            x = np.asarray([int(row["layers"]) for row in values])
            y = np.asarray([as_float(row, "mean") for row in values])
            low = np.asarray([as_float(row, "ci_lower") for row in values])
            high = np.asarray([as_float(row, "ci_upper") for row in values])
            axis.plot(x, y, marker="o", label=labels.get(metric, metric), color=palette(index))
            axis.fill_between(x, low, high, alpha=0.18, color=palette(index))
        axis.set_xlabel("Number of layers")
        axis.set_ylabel(ylabel)
        axis.set_xticks(LAYERS)
        axis.legend(frameon=False, fontsize=8)
        figure.tight_layout()
        save_figure(figure, output, name, formats, dpi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPOSITORY_ROOT / "results",
        help="Directory containing physics_decomposition/ and surrogate_study/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "reproduced_paper_figures",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["png", "pdf"],
        default=["png", "pdf"],
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )
    figure_surrogate_performance(args.results_root, args.output, args.formats, args.dpi)
    figure_error_decomposition(args.results_root, args.output, args.formats, args.dpi)
    figure_last_layer_sensitivity(args.results_root, args.output, args.formats, args.dpi)
    figure_spectral_heatmaps(args.results_root, args.output, args.formats, args.dpi)
    figure_convergence(args.results_root, args.output, args.formats, args.dpi)
    figure_permutation(args.results_root, args.output, args.formats, args.dpi)
    figure_physics_decomposition(args.results_root, args.output, args.formats, args.dpi)
    print(f"Wrote 9 figure sets to {args.output.resolve()}")


if __name__ == "__main__":
    main()
