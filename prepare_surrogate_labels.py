"""Create matched legacy/correction-stage labels for surrogate experiments."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from legacy_model import batch_uploaded_matlab_normal_incidence
from materials import alternating_indices
from surrogate_common import (
    LABEL_DEFINITIONS,
    LABEL_STAGES,
    Dataset,
    discover_datasets,
    label_path,
    sha256,
)
from validated_tmm import batch_coherent_normal_incidence


GENERATED_STAGES = LABEL_STAGES[:-1]


def _allocate(path: Path, shape: tuple[int, int], overwrite: bool) -> np.memmap:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    return open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def prepare_dataset_labels(
    dataset: Dataset,
    *,
    stages: tuple[str, ...],
    batch_size: int,
    overwrite: bool,
) -> Path:
    """Generate requested label arrays without changing designs or splits."""

    invalid = sorted(set(stages) - set(GENERATED_STAGES))
    if invalid:
        raise ValueError(f"cannot generate stages: {', '.join(invalid)}")
    output = dataset.directory / "surrogate_labels"
    output.mkdir(exist_ok=True)
    wavelength = np.load(dataset.directory / "wavelength_nm.npy", mmap_mode="r")
    thickness = np.load(dataset.directory / "thickness_nm.npy", mmap_mode="r")
    targets = {
        stage: _allocate(label_path(dataset.directory, stage), (dataset.samples, dataset.wavelengths), overwrite)
        for stage in stages
    }

    legacy_requested = set(stages) & set(GENERATED_STAGES[:3])
    indices: dict[str, np.ndarray] = {}
    if "stage3_finite_stack_legacy_indices" in stages:
        indices["stage3_finite_stack_legacy_indices"], _ = alternating_indices(
            wavelength, dataset.layers, model="legacy_permittivity"
        )
    if "stage4_corrected_constant_indices" in stages:
        indices["stage4_corrected_constant_indices"], _ = alternating_indices(
            wavelength, dataset.layers, model="corrected_constant"
        )

    for start in range(0, dataset.samples, batch_size):
        stop = min(start + batch_size, dataset.samples)
        design_batch = thickness[start:stop]
        if legacy_requested:
            legacy = batch_uploaded_matlab_normal_incidence(wavelength, design_batch)
            if "stage0_legacy_amplitude" in targets:
                targets["stage0_legacy_amplitude"][start:stop] = legacy.amplitude
            if "stage1_legacy_squared" in targets:
                targets["stage1_legacy_squared"][start:stop] = legacy.amplitude_squared
            if "stage2_legacy_flux_power" in targets:
                targets["stage2_legacy_flux_power"][start:stop] = legacy.flux_normalized_power
        for stage, layer_n in indices.items():
            _, transmittance, _ = batch_coherent_normal_incidence(
                wavelength,
                design_batch,
                layer_n,
                n_incident=1.0,
                n_substrate=1.0,
            )
            targets[stage][start:stop] = transmittance

    for target in targets.values():
        target.flush()
    del targets

    file_records: dict[str, dict[str, object]] = {}
    for stage in LABEL_STAGES:
        path = label_path(dataset.directory, stage)
        if path.is_file():
            array = np.load(path, mmap_mode="r")
            if array.shape != (dataset.samples, dataset.wavelengths):
                raise ValueError(f"unexpected shape for {path}: {array.shape}")
            file_records[stage] = {
                "path_relative_to_dataset": str(path.relative_to(dataset.directory)),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": sha256(path),
                "definition": LABEL_DEFINITIONS[stage],
            }

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study": "matched_label_surrogate_physics_validation",
        "dataset_directory": str(dataset.directory),
        "layers": dataset.layers,
        "samples": dataset.samples,
        "wavelength_points": dataset.wavelengths,
        "geometry": dataset.metadata["geometry"],
        "source_design_sha256": sha256(dataset.directory / "thickness_nm.npy"),
        "source_split_sha256": sha256(dataset.directory / "split.npy"),
        "corrected_target_is_existing_T_npy": True,
        "generated_this_run": list(stages),
        "labels": file_records,
    }
    manifest_path = output / "label_metadata.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--datasets", type=Path, nargs="+")
    parser.add_argument("--expected-layers", type=int, nargs="+")
    parser.add_argument(
        "--stages",
        choices=GENERATED_STAGES,
        nargs="+",
        default=list(GENERATED_STAGES),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    return args


def main() -> None:
    args = parse_args()
    datasets = discover_datasets(
        args.root,
        args.datasets,
        expected_layers=args.expected_layers,
        require_random=True,
    )
    for dataset in datasets:
        path = prepare_dataset_labels(
            dataset,
            stages=tuple(dict.fromkeys(args.stages)),
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )
        print(path)


if __name__ == "__main__":
    main()
