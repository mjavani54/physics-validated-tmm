"""Quantify cumulative corrections from the uploaded MATLAB response to TMM power."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from legacy_model import uploaded_matlab_normal_incidence
from materials import alternating_indices
from validated_tmm import batch_coherent_normal_incidence


CORRECTION_LABELS = (
    "amplitude_to_squared_amplitude",
    "exit_flux_normalization",
    "finite_last_layer_and_air_exit",
    "correct_SiO2_constant_index",
    "material_dispersion",
)


def _load_designs(path: Path, csv_orientation: str) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        designs = np.load(path, mmap_mode="r")
    elif path.suffix.lower() == ".csv":
        designs = np.loadtxt(path, delimiter=",")
        if csv_orientation == "columns_are_samples":
            designs = designs.T
    else:
        raise ValueError("design file must be .npy or .csv")
    designs = np.asarray(designs, dtype=float)
    if designs.ndim == 1:
        designs = designs[None, :]
    if designs.ndim != 2 or not np.all(np.isfinite(designs)):
        raise ValueError("designs must be a finite samples-by-layers matrix")
    # Uploaded CSVs store metres; corrected files store nanometres.
    if np.nanmax(designs) < 1e-3:
        designs = designs * 1e9
    return designs


def _rmse(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((first - second) ** 2, axis=1))


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "maximum": float(np.max(values)),
    }


def analyze(args: argparse.Namespace) -> tuple[Path, Path]:
    designs = _load_designs(args.designs.resolve(), args.csv_orientation)
    rng = np.random.default_rng(args.seed)
    if designs.shape[0] > args.max_samples:
        selected = np.sort(rng.choice(designs.shape[0], args.max_samples, replace=False))
        designs = designs[selected]
    wavelength = np.arange(args.min_nm, args.max_nm + 0.5 * args.step_nm, args.step_nm)
    n_samples, n_layers = designs.shape

    legacy_amplitude = np.empty((n_samples, wavelength.size), dtype=float)
    legacy_squared = np.empty_like(legacy_amplitude)
    legacy_flux = np.empty_like(legacy_amplitude)
    for sample, thickness in enumerate(designs):
        legacy = uploaded_matlab_normal_incidence(wavelength, thickness)
        legacy_amplitude[sample] = legacy.amplitude
        legacy_squared[sample] = legacy.amplitude_squared
        legacy_flux[sample] = legacy.flux_normalized_power

    legacy_indices, labels = alternating_indices(
        wavelength,
        n_layers,
        model="legacy_permittivity",
        start_material=args.start_material,
    )
    corrected_constant_indices, _ = alternating_indices(
        wavelength,
        n_layers,
        model="corrected_constant",
        start_material=args.start_material,
    )
    dispersive_indices, _ = alternating_indices(
        wavelength,
        n_layers,
        model="dispersive",
        start_material=args.start_material,
    )
    _, geometry_t, _ = batch_coherent_normal_incidence(
        wavelength, designs, legacy_indices
    )
    _, corrected_constant_t, _ = batch_coherent_normal_incidence(
        wavelength, designs, corrected_constant_indices
    )
    _, dispersive_t, _ = batch_coherent_normal_incidence(
        wavelength, designs, dispersive_indices
    )

    stages = (
        legacy_amplitude,
        legacy_squared,
        legacy_flux,
        geometry_t,
        corrected_constant_t,
        dispersive_t,
    )
    incremental = {
        label: _rmse(stages[index], stages[index + 1])
        for index, label in enumerate(CORRECTION_LABELS)
    }
    cumulative = {
        "legacy_amplitude_to_final_dispersive_power": _rmse(
            legacy_amplitude, dispersive_t
        ),
        "legacy_flux_power_to_final_dispersive_power": _rmse(
            legacy_flux, dispersive_t
        ),
    }

    perturbed = designs.copy()
    perturbed[:, -1] += args.last_layer_perturbation_nm
    _, perturbed_final_t, _ = batch_coherent_normal_incidence(
        wavelength, perturbed, dispersive_indices
    )
    corrected_last_layer_effect = _rmse(dispersive_t, perturbed_final_t)
    legacy_last_layer_effect = np.empty(n_samples, dtype=float)
    for sample, thickness in enumerate(perturbed):
        legacy_perturbed = uploaded_matlab_normal_incidence(wavelength, thickness)
        legacy_last_layer_effect[sample] = np.sqrt(
            np.mean((legacy_amplitude[sample] - legacy_perturbed.amplitude) ** 2)
        )

    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "error_decomposition_summary.json"
    sample_path = args.output / "error_decomposition_per_sample.csv"
    summary = {
        "samples_analyzed": n_samples,
        "layers": n_layers,
        "layer_materials_from_incident_side": labels,
        "wavelength_min_nm": float(wavelength[0]),
        "wavelength_max_nm": float(wavelength[-1]),
        "wavelength_step_nm": args.step_nm,
        "metric": "per-spectrum RMSE across wavelength",
        "incremental_corrections": {
            label: _distribution(values) for label, values in incremental.items()
        },
        "cumulative_error": {
            label: _distribution(values) for label, values in cumulative.items()
        },
        "last_layer_perturbation_nm": args.last_layer_perturbation_nm,
        "legacy_last_layer_effect": _distribution(legacy_last_layer_effect),
        "corrected_last_layer_effect": _distribution(corrected_last_layer_effect),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    columns = [
        "sample",
        *CORRECTION_LABELS,
        *cumulative.keys(),
        "legacy_last_layer_effect",
        "corrected_last_layer_effect",
    ]
    with sample_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for sample in range(n_samples):
            writer.writerow(
                [
                    sample,
                    *(incremental[label][sample] for label in CORRECTION_LABELS),
                    *(cumulative[label][sample] for label in cumulative),
                    legacy_last_layer_effect[sample],
                    corrected_last_layer_effect[sample],
                ]
            )
    return summary_path, sample_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--csv-orientation",
        choices=("rows_are_samples", "columns_are_samples"),
        default="columns_are_samples",
    )
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--min-nm", type=float, default=430.0)
    parser.add_argument("--max-nm", type=float, default=700.0)
    parser.add_argument("--step-nm", type=float, default=1.0)
    parser.add_argument("--start-material", choices=("SiO2", "TiO2"), default="SiO2")
    parser.add_argument("--last-layer-perturbation-nm", type=float, default=1.0)
    args = parser.parse_args()
    if args.max_samples < 1 or args.step_nm <= 0.0:
        parser.error("max-samples and step-nm must be positive")
    return args


def main() -> None:
    for result in analyze(parse_args()):
        print(result)


if __name__ == "__main__":
    main()
