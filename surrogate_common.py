"""Shared validation and metrics for the matched surrogate study."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


LABEL_STAGES = (
    "stage0_legacy_amplitude",
    "stage1_legacy_squared",
    "stage2_legacy_flux_power",
    "stage3_finite_stack_legacy_indices",
    "stage4_corrected_constant_indices",
    "stage5_corrected_dispersive_power",
)

LABEL_DEFINITIONS = {
    "stage0_legacy_amplitude": (
        "Uploaded MATLAB response abs(t): field amplitude mislabeled as transmission; "
        "the final thickness is unused and the final material is semi-infinite."
    ),
    "stage1_legacy_squared": (
        "Squared legacy field amplitude abs(t)^2; final thickness remains unused."
    ),
    "stage2_legacy_flux_power": (
        "Legacy abs(t)^2 with its exit-index flux multiplier; final thickness remains unused."
    ),
    "stage3_finite_stack_legacy_indices": (
        "Finite air-multilayer-air power transmission using sqrt(1.46) for SiO2 "
        "and sqrt(5.913) for TiO2."
    ),
    "stage4_corrected_constant_indices": (
        "Finite air-multilayer-air power transmission using n(SiO2)=1.46 and "
        "n(TiO2)=sqrt(5.913)."
    ),
    "stage5_corrected_dispersive_power": (
        "Finite air-multilayer-air power transmission using Malitson SiO2 and "
        "DeVore ordinary-ray rutile TiO2 dispersion."
    ),
}


@dataclass(frozen=True)
class Dataset:
    directory: Path
    layers: int
    samples: int
    wavelengths: int
    metadata: dict[str, object]


def load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read valid JSON from {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset(directory: Path, *, require_random: bool = True) -> Dataset:
    directory = directory.resolve()
    required = (
        "metadata.json",
        "wavelength_nm.npy",
        "thickness_nm.npy",
        "split.npy",
        "T.npy",
    )
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{directory}: missing {', '.join(missing)}")
    metadata = load_json(directory / "metadata.json")
    try:
        layers = int(metadata["layers"])
        samples = int(metadata["samples"])
        wavelengths = int(metadata["wavelength_points"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid dimensions in {directory / 'metadata.json'}") from error
    if require_random and metadata.get("thickness_source") != "generated_independent_uniform":
        raise ValueError(f"{directory}: expected independently generated random designs")
    expected_physics = {
        "geometry": "air-(finite multilayer)-air",
        "incidence": "normal",
        "material_model": "dispersive",
        "n_incident": 1.0,
        "n_substrate": 1.0,
    }
    for key, expected in expected_physics.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"{directory}: metadata {key}={metadata.get(key)!r}, expected {expected!r}"
            )
    expected_materials = [
        "SiO2" if layer % 2 == 0 else "TiO2" for layer in range(layers)
    ]
    if metadata.get("layer_materials_from_incident_side") != expected_materials:
        raise ValueError(
            f"{directory}: surrogate study requires an alternating SiO2-first stack"
        )
    wavelength = np.load(directory / "wavelength_nm.npy", mmap_mode="r")
    thickness = np.load(directory / "thickness_nm.npy", mmap_mode="r")
    split = np.load(directory / "split.npy", mmap_mode="r")
    corrected = np.load(directory / "T.npy", mmap_mode="r")
    if wavelength.shape != (wavelengths,):
        raise ValueError(f"{directory}: wavelength shape mismatch")
    if thickness.shape != (samples, layers):
        raise ValueError(f"{directory}: thickness shape mismatch")
    if split.shape != (samples,) or not set(np.unique(split)).issubset({0, 1, 2}):
        raise ValueError(f"{directory}: invalid split array")
    if corrected.shape != (samples, wavelengths):
        raise ValueError(f"{directory}: corrected target shape mismatch")
    return Dataset(directory, layers, samples, wavelengths, metadata)


def discover_datasets(
    root: Path,
    explicit: Iterable[Path] | None = None,
    *,
    expected_layers: Iterable[int] | None = None,
    require_random: bool = True,
) -> list[Dataset]:
    if explicit:
        candidates = [Path(path).resolve() for path in explicit]
    else:
        candidates = sorted(
            path.parent.resolve() for path in root.resolve().rglob("metadata.json")
        )
    datasets: list[Dataset] = []
    for candidate in candidates:
        try:
            datasets.append(inspect_dataset(candidate, require_random=require_random))
        except FileNotFoundError:
            if explicit:
                raise
    if not datasets:
        raise FileNotFoundError(f"no complete corrected datasets found under {root.resolve()}")
    by_layer: dict[int, Dataset] = {}
    for dataset in datasets:
        if dataset.layers in by_layer:
            raise ValueError(
                f"duplicate N={dataset.layers} datasets: {by_layer[dataset.layers].directory} "
                f"and {dataset.directory}"
            )
        by_layer[dataset.layers] = dataset
    if expected_layers is not None:
        expected = sorted(set(int(value) for value in expected_layers))
        found = sorted(by_layer)
        if found != expected:
            raise ValueError(f"layer-count mismatch: expected {expected}, found {found}")
    ordered = [by_layer[layer] for layer in sorted(by_layer)]
    reference = ordered[0]
    reference_wavelength = np.load(
        reference.directory / "wavelength_nm.npy", mmap_mode="r"
    )
    comparable_fields = (
        "geometry",
        "incidence",
        "coherence",
        "n_incident",
        "n_substrate",
        "wavelength_min_nm",
        "wavelength_max_nm",
        "wavelength_step_nm",
        "wavelength_points",
        "material_model",
        "thickness_source",
        "thickness_distribution",
        "seed",
    )
    for dataset in ordered[1:]:
        for field in comparable_fields:
            if dataset.metadata.get(field) != reference.metadata.get(field):
                raise ValueError(
                    f"datasets are not comparable: {field} differs between "
                    f"{reference.directory} and {dataset.directory}"
                )
        wavelength = np.load(dataset.directory / "wavelength_nm.npy", mmap_mode="r")
        if not np.array_equal(wavelength, reference_wavelength):
            raise ValueError(
                f"datasets use different wavelength arrays: {reference.directory} and "
                f"{dataset.directory}"
            )
    return ordered


def label_path(dataset_directory: Path, label: str) -> Path:
    if label not in LABEL_STAGES:
        raise ValueError(f"unknown label stage: {label}")
    if label == "stage5_corrected_dispersive_power":
        return dataset_directory / "T.npy"
    return dataset_directory / "surrogate_labels" / f"{label}.npy"


def mse_decomposition(
    prediction: np.ndarray,
    training_label: np.ndarray,
    corrected_target: np.ndarray,
) -> dict[str, float]:
    """Exact decomposition of prediction error relative to corrected physics.

    ``prediction-corrected = (prediction-training_label) +
    (training_label-corrected)``.  The cross term is retained, so the reported
    components close exactly up to floating-point roundoff.
    """

    prediction_array = np.asarray(prediction, dtype=np.float64)
    label_array = np.asarray(training_label, dtype=np.float64)
    corrected_array = np.asarray(corrected_target, dtype=np.float64)
    if prediction_array.shape != label_array.shape or label_array.shape != corrected_array.shape:
        raise ValueError("prediction, training_label, and corrected_target must share a shape")
    surrogate_error = prediction_array - label_array
    label_error = label_array - corrected_array
    total_error = prediction_array - corrected_array
    surrogate_mse = float(np.mean(surrogate_error**2))
    label_mse = float(np.mean(label_error**2))
    cross_term = float(2.0 * np.mean(surrogate_error * label_error))
    total_mse = float(np.mean(total_error**2))
    reconstructed = surrogate_mse + label_mse + cross_term
    return {
        "total_corrected_mse": total_mse,
        "surrogate_mse": surrogate_mse,
        "label_definition_mse": label_mse,
        "cross_term": cross_term,
        "reconstructed_total_mse": reconstructed,
        "closure_residual": total_mse - reconstructed,
    }
