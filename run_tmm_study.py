"""Run the corrected multilayer workflow from one command.

Example
-------
python run_tmm_study.py --layers 20 --samples 200000 \
    --min-thickness 30 --max-thickness 70 --decomposition-samples 50000
"""

from __future__ import annotations

import argparse
import json
import unittest
from pathlib import Path

import numpy as np

from csv_export import export_dataset_csv
from error_decomposition import analyze
from generate_dataset import generate
from materials import alternating_indices
from validated_tmm import coherent_normal_incidence, recursive_reflectance


PACKAGE_ROOT = Path(__file__).resolve().parent


def _number_slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def _run_installed_self_checks() -> None:
    """Run core numerical checks when repository tests are not installed."""

    wavelength = np.linspace(430.0, 700.0, 271)
    thickness = np.array([34.5, 61.2, 47.8, 69.1])
    indices, _ = alternating_indices(wavelength, thickness.size)
    matrix = coherent_normal_incidence(wavelength, thickness, indices)
    recursive = recursive_reflectance(wavelength, thickness, indices)
    if not np.allclose(matrix.R, recursive, rtol=2e-13, atol=2e-14):
        raise RuntimeError("characteristic-matrix/recursion self-check failed")
    if not np.allclose(matrix.R + matrix.T + matrix.A, 1.0, atol=2e-14):
        raise RuntimeError("energy-conservation self-check failed")

    interface = coherent_normal_incidence(
        [550.0], [], [], n_incident=1.0, n_substrate=1.5
    )
    expected_r = ((1.0 - 1.5) / (1.0 + 1.5)) ** 2
    if not np.isclose(interface.R[0], expected_r, rtol=0.0, atol=1e-14):
        raise RuntimeError("analytic Fresnel-interface self-check failed")
    print("Installed-package numerical self-checks: OK")


def run_solver_tests() -> None:
    tests_directory = PACKAGE_ROOT / "tests"
    if not tests_directory.is_dir():
        _run_installed_self_checks()
        return
    suite = unittest.defaultTestLoader.discover(str(tests_directory))
    if suite.countTestCases() == 0:
        _run_installed_self_checks()
        return
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("solver validation failed; dataset generation stopped")


def inspect_dataset(output: Path, batch_size: int) -> dict[str, object]:
    thickness = np.load(output / "thickness_nm.npy", mmap_mode="r")
    wavelength = np.load(output / "wavelength_nm.npy", mmap_mode="r")
    reflectance = np.load(output / "R.npy", mmap_mode="r")
    transmittance = np.load(output / "T.npy", mmap_mode="r")
    absorptance = np.load(output / "A.npy", mmap_mode="r")
    split = np.load(output / "split.npy", mmap_mode="r")

    expected_response_shape = (thickness.shape[0], wavelength.size)
    for name, array in (
        ("R", reflectance),
        ("T", transmittance),
        ("A", absorptance),
    ):
        if array.shape != expected_response_shape:
            raise RuntimeError(
                f"{name}.npy has shape {array.shape}; expected {expected_response_shape}"
            )
    if split.shape != (thickness.shape[0],):
        raise RuntimeError("split.npy has an incompatible shape")

    maximum_energy_residual = 0.0
    minimum_r = minimum_t = minimum_a = float("inf")
    maximum_r = maximum_t = maximum_a = float("-inf")
    all_finite = True
    for start in range(0, thickness.shape[0], batch_size):
        stop = min(start + batch_size, thickness.shape[0])
        batch_r = np.asarray(reflectance[start:stop], dtype=float)
        batch_t = np.asarray(transmittance[start:stop], dtype=float)
        batch_a = np.asarray(absorptance[start:stop], dtype=float)
        all_finite = all_finite and bool(
            np.all(np.isfinite(batch_r))
            and np.all(np.isfinite(batch_t))
            and np.all(np.isfinite(batch_a))
        )
        maximum_energy_residual = max(
            maximum_energy_residual,
            float(np.max(np.abs(batch_r + batch_t + batch_a - 1.0))),
        )
        minimum_r = min(minimum_r, float(np.min(batch_r)))
        maximum_r = max(maximum_r, float(np.max(batch_r)))
        minimum_t = min(minimum_t, float(np.min(batch_t)))
        maximum_t = max(maximum_t, float(np.max(batch_t)))
        minimum_a = min(minimum_a, float(np.min(batch_a)))
        maximum_a = max(maximum_a, float(np.max(batch_a)))

    if not all_finite:
        raise RuntimeError("the generated response contains NaN or infinity")
    split_counts = {
        "train": int(np.sum(split == 0)),
        "validation": int(np.sum(split == 1)),
        "test": int(np.sum(split == 2)),
    }
    return {
        "dataset_directory": str(output),
        "thickness_shape": list(thickness.shape),
        "response_shape": list(transmittance.shape),
        "wavelength_shape": list(wavelength.shape),
        "wavelength_min_nm": float(wavelength[0]),
        "wavelength_max_nm": float(wavelength[-1]),
        "split_counts": split_counts,
        "all_values_finite": all_finite,
        "maximum_stored_energy_residual": maximum_energy_residual,
        "R_range": [minimum_r, maximum_r],
        "T_range": [minimum_t, maximum_t],
        "A_range": [minimum_a, maximum_a],
        "training_inputs": str(output / "thickness_nm.npy"),
        "training_targets": str(output / "T.npy"),
        "split_file": str(output / "split.npy"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="default: corrected_random_NXX_SAMPLESsamples_dMINtoMAXnm",
    )
    parser.add_argument(
        "--designs",
        type=Path,
        help="optional original thesis DS.csv or thickness_nm.npy for paired analysis",
    )
    parser.add_argument(
        "--csv-orientation",
        choices=("rows_are_samples", "columns_are_samples"),
        default="columns_are_samples",
    )
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--decomposition-samples", type=int, default=1000)
    parser.add_argument("--min-nm", type=float, default=430.0)
    parser.add_argument("--max-nm", type=float, default=700.0)
    parser.add_argument("--step-nm", type=float, default=1.0)
    parser.add_argument(
        "--min-thickness",
        "--thickness-min-nm",
        dest="thickness_min_nm",
        type=float,
        default=30.0,
        help="minimum random layer thickness in nm",
    )
    parser.add_argument(
        "--max-thickness",
        "--thickness-max-nm",
        dest="thickness_max_nm",
        type=float,
        default=70.0,
        help="maximum random layer thickness in nm",
    )
    parser.add_argument(
        "--model",
        choices=("dispersive", "corrected_constant", "legacy_permittivity"),
        default="dispersive",
    )
    parser.add_argument("--start-material", choices=("SiO2", "TiO2"), default="SiO2")
    parser.add_argument("--tio2-nk-table", type=Path)
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="retain only compact .npy arrays; CSV export is enabled by default",
    )
    parser.add_argument("--csv-chunk-size", type=int, default=2048)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (
        args.layers < 1
        or args.samples < 1
        or args.batch_size < 1
        or args.csv_chunk_size < 1
    ):
        parser.error("layers, samples, batch-size, and csv-chunk-size must be positive")
    if args.decomposition_samples < 0:
        parser.error("decomposition-samples cannot be negative")
    if args.thickness_min_nm < 0.0 or args.thickness_max_nm <= args.thickness_min_nm:
        parser.error("require 0 <= min-thickness < max-thickness")
    if args.output is None:
        minimum = _number_slug(args.thickness_min_nm)
        maximum = _number_slug(args.thickness_max_nm)
        source = "paired" if args.designs is not None else "random"
        args.output = Path(
            f"corrected_{source}_N{args.layers:02d}_{args.samples}samples_"
            f"d{minimum}to{maximum}nm"
        )
    return args


def main() -> None:
    args = parse_args()
    if not args.skip_tests:
        run_solver_tests()

    generation_args = argparse.Namespace(
        output=args.output,
        layers=args.layers,
        samples=args.samples,
        designs=args.designs,
        csv_orientation=args.csv_orientation,
        seed=args.seed,
        batch_size=args.batch_size,
        thickness_min_nm=args.thickness_min_nm,
        thickness_max_nm=args.thickness_max_nm,
        min_nm=args.min_nm,
        max_nm=args.max_nm,
        step_nm=args.step_nm,
        model=args.model,
        start_material=args.start_material,
        tio2_nk_table=args.tio2_nk_table,
        overwrite=args.overwrite,
    )
    output = generate(generation_args)
    summary = inspect_dataset(output, args.batch_size)

    if args.no_csv:
        summary["csv_exports"] = None
        summary["csv_export_note"] = "Skipped by --no-csv."
    else:
        summary["csv_exports"] = export_dataset_csv(
            output,
            chunk_size=args.csv_chunk_size,
        )
        summary["csv_export_note"] = (
            "CSV matrices use samples as rows; layer or wavelength values are columns."
        )

    decomposition_summary: Path | None = None
    decomposition_note: str | None = None
    if args.decomposition_samples > 0:
        if args.min_nm < 430.0 or args.tio2_nk_table is not None:
            decomposition_note = (
                "Skipped: the built-in legacy-to-dispersive decomposition is restricted "
                "to the cited 430–700 nm benchmark."
            )
        else:
            decomposition_args = argparse.Namespace(
                designs=output / "thickness_nm.npy",
                output=output / "decomposition",
                csv_orientation="rows_are_samples",
                max_samples=min(args.decomposition_samples, args.samples),
                seed=args.seed,
                min_nm=args.min_nm,
                max_nm=args.max_nm,
                step_nm=args.step_nm,
                start_material=args.start_material,
                last_layer_perturbation_nm=1.0,
            )
            decomposition_summary, _ = analyze(decomposition_args)

    summary["decomposition_summary"] = (
        str(decomposition_summary) if decomposition_summary is not None else None
    )
    summary["decomposition_note"] = decomposition_note
    summary_path = output / "workflow_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\nTMM WORKFLOW COMPLETED")
    print(f"Dataset: {output}")
    print(f"Inputs X: {tuple(summary['thickness_shape'])}")
    print(f"Targets T: {tuple(summary['response_shape'])}")
    print(f"Splits: {summary['split_counts']}")
    print(
        "Maximum stored R+T+A residual: "
        f"{summary['maximum_stored_energy_residual']:.3e}"
    )
    if decomposition_summary is not None:
        print(f"Error decomposition: {decomposition_summary}")
    elif decomposition_note is not None:
        print(decomposition_note)
    if summary["csv_exports"] is not None:
        print(f"CSV files: {output / 'design_parameters_nm.csv'}")
        print(f"           {output / 'reflection.csv'}")
        print(f"           {output / 'transmission.csv'}")
    print(f"Workflow summary: {summary_path}")


if __name__ == "__main__":
    main()
