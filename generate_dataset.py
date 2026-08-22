"""Generate traceable air–multilayer–air datasets with the corrected solver."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from materials import (
    DEVORE_DOI,
    MALITSON_DOI,
    alternating_indices,
    load_nk_table,
    n_sio2_malitson,
)
from validated_tmm import batch_coherent_normal_incidence


def _wavelength_grid(minimum_nm: float, maximum_nm: float, step_nm: float) -> np.ndarray:
    if minimum_nm <= 0.0 or maximum_nm <= minimum_nm or step_nm <= 0.0:
        raise ValueError("wavelength limits and step must be positive and ordered")
    count_float = (maximum_nm - minimum_nm) / step_nm
    count = int(round(count_float))
    if not np.isclose(count_float, count, rtol=0.0, atol=1e-10):
        raise ValueError("wavelength span must be an integer multiple of step_nm")
    return np.linspace(minimum_nm, maximum_nm, count + 1, dtype=float)


def _indices_with_measured_tio2(
    wavelength_nm: np.ndarray,
    n_layers: int,
    start_material: str,
    table_path: Path,
) -> tuple[np.ndarray, list[str]]:
    sio2 = n_sio2_malitson(wavelength_nm).astype(complex)
    tio2 = load_nk_table(table_path, wavelength_nm)
    labels: list[str] = []
    rows: list[np.ndarray] = []
    for layer in range(n_layers):
        use_sio2 = (layer % 2 == 0) == (start_material == "SiO2")
        labels.append("SiO2" if use_sio2 else "TiO2")
        rows.append(sio2 if use_sio2 else tio2)
    return np.stack(rows, axis=0), labels


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_source_designs(
    path: Path,
    *,
    csv_orientation: str,
    layers: int,
    samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Load thesis designs and return selected thicknesses in nanometres."""

    if not path.exists():
        raise FileNotFoundError(f"design file not found: {path}")
    if path.suffix.lower() == ".npy":
        designs = np.load(path, mmap_mode="r")
    elif path.suffix.lower() == ".csv":
        designs = np.loadtxt(path, delimiter=",")
        if csv_orientation == "columns_are_samples":
            designs = designs.T
    else:
        raise ValueError("--designs must point to a .npy or .csv file")

    designs = np.asarray(designs, dtype=float)
    if designs.ndim == 1:
        designs = designs[None, :]
    if designs.ndim != 2 or not np.all(np.isfinite(designs)):
        raise ValueError("designs must be a finite samples-by-layers matrix")
    if designs.shape[1] != layers:
        raise ValueError(
            f"--layers={layers}, but the design file contains {designs.shape[1]} layers"
        )
    if samples > designs.shape[0]:
        raise ValueError(
            f"requested {samples} samples, but the design file has only {designs.shape[0]}"
        )
    if np.any(designs < 0.0):
        raise ValueError("design thicknesses must be non-negative")

    # Uploaded thesis CSVs store metres; corrected files store nanometres.
    if np.max(designs) < 1e-3:
        designs = designs * 1e9
    if samples == designs.shape[0]:
        source_indices = np.arange(samples, dtype=np.int64)
    else:
        source_indices = np.sort(rng.choice(designs.shape[0], samples, replace=False))
    return np.asarray(designs[source_indices], dtype=np.float32), source_indices


def generate(args: argparse.Namespace) -> Path:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{output} is not empty; choose another directory or pass --overwrite"
        )
    output.mkdir(parents=True, exist_ok=True)

    wavelength = _wavelength_grid(args.min_nm, args.max_nm, args.step_nm)
    if args.tio2_nk_table is None:
        layer_n, labels = alternating_indices(
            wavelength,
            args.layers,
            model=args.model,
            start_material=args.start_material,
        )
        material_model = args.model
    else:
        layer_n, labels = _indices_with_measured_tio2(
            wavelength,
            args.layers,
            args.start_material,
            args.tio2_nk_table.resolve(),
        )
        material_model = "Malitson_SiO2_plus_measured_TiO2_nk"

    rng = np.random.default_rng(args.seed)
    source_design_path: str | None = None
    source_indices: np.ndarray | None = None
    if getattr(args, "designs", None) is None:
        thickness = rng.uniform(
            args.thickness_min_nm,
            args.thickness_max_nm,
            size=(args.samples, args.layers),
        ).astype(np.float32)
        thickness_source = "generated_independent_uniform"
    else:
        resolved_designs = args.designs.resolve()
        thickness, source_indices = _load_source_designs(
            resolved_designs,
            csv_orientation=args.csv_orientation,
            layers=args.layers,
            samples=args.samples,
            rng=rng,
        )
        source_design_path = str(resolved_designs)
        thickness_source = "loaded_from_existing_design_file"

    split = np.empty(args.samples, dtype=np.uint8)
    n_train = int(round(0.8 * args.samples))
    n_validation = int(round(0.1 * args.samples))
    split[:n_train] = 0
    split[n_train : n_train + n_validation] = 1
    split[n_train + n_validation :] = 2
    split = split[rng.permutation(args.samples)]

    np.save(output / "wavelength_nm.npy", wavelength)
    np.save(output / "thickness_nm.npy", thickness)
    np.save(output / "split.npy", split)
    if source_indices is not None:
        np.save(output / "source_sample_index.npy", source_indices)
    elif args.overwrite and (output / "source_sample_index.npy").exists():
        # Remove only this known stale provenance file when changing paired
        # output back to randomly generated output in the same directory.
        (output / "source_sample_index.npy").unlink()
    reflectance = open_memmap(
        output / "R.npy", mode="w+", dtype=np.float32, shape=(args.samples, wavelength.size)
    )
    transmittance = open_memmap(
        output / "T.npy", mode="w+", dtype=np.float32, shape=(args.samples, wavelength.size)
    )
    absorptance = open_memmap(
        output / "A.npy", mode="w+", dtype=np.float32, shape=(args.samples, wavelength.size)
    )

    max_energy_residual = 0.0
    for start in range(0, args.samples, args.batch_size):
        stop = min(start + args.batch_size, args.samples)
        batch_r, batch_t, batch_a = batch_coherent_normal_incidence(
            wavelength,
            thickness[start:stop],
            layer_n,
            n_incident=1.0,
            n_substrate=1.0,
        )
        reflectance[start:stop] = batch_r
        transmittance[start:stop] = batch_t
        absorptance[start:stop] = batch_a
        max_energy_residual = max(
            max_energy_residual,
            float(np.max(np.abs(batch_r + batch_t + batch_a - 1.0))),
        )
    reflectance.flush()
    transmittance.flush()
    absorptance.flush()
    del reflectance, transmittance, absorptance

    data_files = [
        "wavelength_nm.npy",
        "thickness_nm.npy",
        "split.npy",
        "R.npy",
        "T.npy",
        "A.npy",
    ]
    if source_indices is not None:
        data_files.append("source_sample_index.npy")
    hashes = {name: _sha256(output / name) for name in data_files}
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "geometry": "air-(finite multilayer)-air",
        "incidence": "normal",
        "coherence": "coherent",
        "polarization": "TE=TM at normal incidence",
        "n_incident": 1.0,
        "n_substrate": 1.0,
        "layers": args.layers,
        "layer_materials_from_incident_side": labels,
        "samples": args.samples,
        "thickness_source": thickness_source,
        "source_design_path": source_design_path,
        "source_csv_orientation": (
            args.csv_orientation if source_design_path is not None else None
        ),
        "thickness_distribution": (
            "independent uniform" if source_design_path is None else "inherited"
        ),
        "thickness_min_nm": float(np.min(thickness)),
        "thickness_max_nm": float(np.max(thickness)),
        "wavelength_min_nm": float(wavelength[0]),
        "wavelength_max_nm": float(wavelength[-1]),
        "wavelength_step_nm": args.step_nm,
        "wavelength_points": wavelength.size,
        "material_model": material_model,
        "material_citations": {
            "SiO2_Malitson": MALITSON_DOI,
            "TiO2_DeVore_ordinary_rutile": DEVORE_DOI,
        },
        "complex_index_convention": "N=n-1j*k",
        "rng": "numpy.random.Generator(PCG64)",
        "seed": args.seed,
        "array_orientation": "samples x features_or_wavelengths",
        "split_codes": {"0": "train", "1": "validation", "2": "test"},
        "split_target_fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
        "output_dtype": "float32 except wavelength_nm=float64 and split=uint8",
        "maximum_energy_identity_residual_before_float32_storage": max_energy_residual,
        "sha256": hashes,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument(
        "--designs",
        type=Path,
        help="optional original .csv or .npy thickness file for a paired study",
    )
    parser.add_argument(
        "--csv-orientation",
        choices=("rows_are_samples", "columns_are_samples"),
        default="columns_are_samples",
        help="orientation of --designs when it is a CSV",
    )
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--thickness-min-nm", type=float, default=30.0)
    parser.add_argument("--thickness-max-nm", type=float, default=70.0)
    parser.add_argument("--min-nm", type=float, default=430.0)
    parser.add_argument("--max-nm", type=float, default=700.0)
    parser.add_argument("--step-nm", type=float, default=1.0)
    parser.add_argument(
        "--model",
        choices=("dispersive", "corrected_constant", "legacy_permittivity"),
        default="dispersive",
    )
    parser.add_argument("--start-material", choices=("SiO2", "TiO2"), default="SiO2")
    parser.add_argument(
        "--tio2-nk-table",
        type=Path,
        help="optional CSV with wavelength_nm,n,k; enables a validated 400 nm lower limit",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.layers < 1 or args.samples < 1 or args.batch_size < 1:
        parser.error("layers, samples, and batch-size must be positive")
    if args.thickness_min_nm < 0.0 or args.thickness_max_nm <= args.thickness_min_nm:
        parser.error("invalid thickness interval")
    return args


def main() -> None:
    destination = generate(parse_args())
    print(destination)


if __name__ == "__main__":
    main()
