"""Train one controlled multilayer surrogate and quantify physics-label error."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from legacy_model import batch_uploaded_matlab_normal_incidence
from materials import alternating_indices
from surrogate_common import (
    LABEL_STAGES,
    inspect_dataset,
    label_path,
    mse_decomposition,
    sha256,
)
from validated_tmm import batch_coherent_normal_incidence


def _require_torch() -> Any:
    try:
        import torch
        import torch.utils.data  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required for training. Install a CUDA-compatible build "
            "from https://pytorch.org/get-started/locally/ and retry."
        ) from error
    return torch


def _streaming_mean_std(array: np.ndarray, indices: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(array.shape[1], dtype=np.float64)
    total_squared = np.zeros(array.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, indices.size, batch_size):
        selected = indices[start : start + batch_size]
        batch = np.asarray(array[selected], dtype=np.float64)
        total += batch.sum(axis=0)
        total_squared += np.square(batch).sum(axis=0)
        count += batch.shape[0]
    mean = total / count
    variance = np.maximum(total_squared / count - mean**2, 0.0)
    standard_deviation = np.sqrt(variance)
    standard_deviation[standard_deviation < 1e-8] = 1.0
    return mean.astype(np.float32), standard_deviation.astype(np.float32)


def _fixed_subset(
    indices: np.ndarray,
    maximum: int,
    *,
    subset_seed: int,
    split_code: int,
) -> np.ndarray:
    """Cap one split independently of the model-training seed."""

    available = np.asarray(indices, dtype=np.int64)
    if maximum == 0 or available.size <= maximum:
        return available
    rng = np.random.default_rng(subset_seed + 1009 * split_code)
    return np.sort(rng.choice(available, maximum, replace=False))


def _selected_indices_sha256(
    train: np.ndarray, validation: np.ndarray, test: np.ndarray
) -> str:
    digest = hashlib.sha256()
    for name, values in (("train", train), ("validation", validation), ("test", test)):
        digest.update(name.encode("ascii"))
        contiguous = np.ascontiguousarray(values, dtype=np.int64)
        digest.update(contiguous.shape[0].to_bytes(8, byteorder="little", signed=False))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _integrated_response(
    spectra: np.ndarray, wavelength_nm: np.ndarray
) -> np.ndarray:
    """Return wavelength-averaged response across supported NumPy versions.

    NumPy 2.x renamed ``trapz`` to ``trapezoid`` and later removed the old
    alias. Prefer the current API while retaining support for NumPy 1.24.
    """

    wavelength = np.asarray(wavelength_nm, dtype=float)
    if wavelength.ndim != 1 or wavelength.size < 2:
        raise ValueError("wavelength_nm must contain at least two points")
    span = float(wavelength[-1] - wavelength[0])
    if span <= 0.0 or np.any(np.diff(wavelength) <= 0.0):
        raise ValueError("wavelength_nm must be strictly increasing")
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return trapezoid(spectra, wavelength, axis=1) / span


def _predict(
    torch: Any,
    model: Any,
    thickness: np.ndarray,
    indices: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    device: Any,
    batch_size: int,
) -> np.ndarray:
    output = np.empty((indices.size, y_mean.size), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, indices.size, batch_size):
            stop = min(start + batch_size, indices.size)
            x = (np.asarray(thickness[indices[start:stop]], dtype=np.float32) - x_mean) / x_std
            tensor = torch.from_numpy(x).to(device, non_blocking=True)
            normalized = model(tensor).cpu().numpy()
            output[start:stop] = normalized * y_std + y_mean
    return output


def _predict_designs(
    torch: Any,
    model: Any,
    designs: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    device: Any,
    batch_size: int,
) -> np.ndarray:
    output = np.empty((designs.shape[0], y_mean.size), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, designs.shape[0], batch_size):
            stop = min(start + batch_size, designs.shape[0])
            x = (np.asarray(designs[start:stop], dtype=np.float32) - x_mean) / x_std
            normalized = model(torch.from_numpy(x).to(device)).cpu().numpy()
            output[start:stop] = normalized * y_std + y_mean
    return output


def _physics_label(label: str, wavelength: np.ndarray, thickness: np.ndarray) -> np.ndarray:
    if label in LABEL_STAGES[:3]:
        legacy = batch_uploaded_matlab_normal_incidence(wavelength, thickness)
        return {
            "stage0_legacy_amplitude": legacy.amplitude,
            "stage1_legacy_squared": legacy.amplitude_squared,
            "stage2_legacy_flux_power": legacy.flux_normalized_power,
        }[label]
    model_name = {
        "stage3_finite_stack_legacy_indices": "legacy_permittivity",
        "stage4_corrected_constant_indices": "corrected_constant",
        "stage5_corrected_dispersive_power": "dispersive",
    }[label]
    layer_n, _ = alternating_indices(wavelength, thickness.shape[1], model=model_name)
    return batch_coherent_normal_incidence(wavelength, thickness, layer_n)[1]


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def train(args: argparse.Namespace) -> Path:
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch = _require_torch()
    dataset = inspect_dataset(args.dataset, require_random=not args.allow_paired)
    training_path = label_path(dataset.directory, args.label)
    if not training_path.is_file():
        raise FileNotFoundError(
            f"training labels not found: {training_path}. Run prepare_surrogate_labels.py first."
        )
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{output} is not empty; choose another path or pass --overwrite")
    output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a CUDA device was requested, but torch.cuda.is_available() is false")

    wavelength = np.load(dataset.directory / "wavelength_nm.npy")
    thickness = np.load(dataset.directory / "thickness_nm.npy", mmap_mode="r")
    split = np.load(dataset.directory / "split.npy", mmap_mode="r")
    target = np.load(training_path, mmap_mode="r")
    corrected = np.load(dataset.directory / "T.npy", mmap_mode="r")
    expected_shape = (dataset.samples, dataset.wavelengths)
    if target.shape != expected_shape:
        raise ValueError(f"label shape {target.shape} does not match {expected_shape}")
    available_train_indices = np.flatnonzero(split == 0)
    available_validation_indices = np.flatnonzero(split == 1)
    available_test_indices = np.flatnonzero(split == 2)
    if min(
        available_train_indices.size,
        available_validation_indices.size,
        available_test_indices.size,
    ) == 0:
        raise ValueError("train, validation, and test splits must all be non-empty")
    train_indices = _fixed_subset(
        available_train_indices,
        args.max_train_samples,
        subset_seed=args.subset_seed,
        split_code=0,
    )
    validation_indices = _fixed_subset(
        available_validation_indices,
        args.max_validation_samples,
        subset_seed=args.subset_seed,
        split_code=1,
    )
    test_indices = _fixed_subset(
        available_test_indices,
        args.max_test_samples,
        subset_seed=args.subset_seed,
        split_code=2,
    )

    x_train = np.asarray(thickness[train_indices], dtype=np.float64)
    x_mean = x_train.mean(axis=0).astype(np.float32)
    x_std = x_train.std(axis=0).astype(np.float32)
    x_std[x_std < 1e-8] = 1.0
    del x_train
    y_mean, y_std = _streaming_mean_std(target, train_indices, args.statistics_batch_size)

    def tensor_dataset(selected: np.ndarray) -> Any:
        # Materialize only the requested split.  This avoids millions of small
        # random memmap reads during shuffled training while keeping the large
        # source arrays authoritative and unchanged.
        x = (
            np.asarray(thickness[selected], dtype=np.float32) - x_mean[None, :]
        ) / x_std[None, :]
        y = (
            np.asarray(target[selected], dtype=np.float32) - y_mean[None, :]
        ) / y_std[None, :]
        return torch.utils.data.TensorDataset(
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(y)),
        )

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = torch.utils.data.DataLoader(
        tensor_dataset(train_indices), shuffle=True, generator=generator, **loader_options
    )
    validation_loader = torch.utils.data.DataLoader(
        tensor_dataset(validation_indices), shuffle=False, **loader_options
    )

    layers: list[Any] = []
    width = dataset.layers
    for _ in range(args.hidden_layers):
        layers.extend((torch.nn.Linear(width, args.hidden_width), torch.nn.ReLU()))
        width = args.hidden_width
    layers.append(torch.nn.Linear(width, dataset.wavelengths))
    model = torch.nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = torch.nn.MSELoss()

    best_validation = math.inf
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    history: list[list[object]] = []
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum = 0.0
        train_count = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.detach().cpu()) * batch_x.shape[0]
            train_count += batch_x.shape[0]

        model.eval()
        validation_sum = 0.0
        validation_count = 0
        with torch.no_grad():
            for batch_x, batch_y in validation_loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                loss = criterion(model(batch_x), batch_y)
                validation_sum += float(loss.detach().cpu()) * batch_x.shape[0]
                validation_count += batch_x.shape[0]
        train_loss = train_sum / train_count
        validation_loss = validation_sum / validation_count
        improved = validation_loss < best_validation - args.minimum_delta
        if improved:
            best_validation = validation_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append([epoch, train_loss, validation_loss, int(improved)])
        print(
            f"epoch={epoch:03d} train={train_loss:.7g} val={validation_loss:.7g} "
            f"best={best_validation:.7g}",
            flush=True,
        )
        if epochs_without_improvement >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)

    # Persist the expensive fit before post-training diagnostics. If an
    # evaluation step fails, the trained weights and split indices survive.
    checkpoint = {
        "model_state_dict": best_state,
        "layers": dataset.layers,
        "wavelength_nm": wavelength,
        "label": args.label,
        "hidden_layers": args.hidden_layers,
        "hidden_width": args.hidden_width,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_normalized_mse": best_validation,
    }
    torch.save(checkpoint, output / "best_model.pt")
    np.savez_compressed(
        output / "selected_split_indices.npz",
        train=train_indices,
        validation=validation_indices,
        test=test_indices,
    )
    _write_csv(
        output / "training_history.csv",
        [
            "epoch",
            "train_normalized_mse",
            "validation_normalized_mse",
            "new_best",
        ],
        history,
    )

    prediction = _predict(
        torch,
        model,
        thickness,
        test_indices,
        x_mean,
        x_std,
        y_mean,
        y_std,
        device,
        args.evaluation_batch_size,
    )
    test_label = np.asarray(target[test_indices], dtype=np.float32)
    test_corrected = np.asarray(corrected[test_indices], dtype=np.float32)
    decomposition = mse_decomposition(prediction, test_label, test_corrected)
    own_rmse = float(np.sqrt(decomposition["surrogate_mse"]))
    corrected_rmse = float(np.sqrt(decomposition["total_corrected_mse"]))
    label_rmse = float(np.sqrt(decomposition["label_definition_mse"]))
    own_error = prediction.astype(np.float64) - test_label
    corrected_error = prediction.astype(np.float64) - test_corrected
    per_wavelength_own = np.sqrt(np.mean(own_error**2, axis=0))
    per_wavelength_corrected = np.sqrt(np.mean(corrected_error**2, axis=0))
    integrated_prediction = _integrated_response(prediction, wavelength)
    integrated_label = _integrated_response(test_label, wavelength)
    integrated_corrected = _integrated_response(test_corrected, wavelength)

    permutation_rng = np.random.default_rng(args.seed + 9001)
    baseline_own_mse = decomposition["surrogate_mse"]
    baseline_corrected_mse = decomposition["total_corrected_mse"]
    permutation_rows: list[list[object]] = []
    test_designs = np.asarray(thickness[test_indices], dtype=np.float32)
    for layer in range(dataset.layers):
        own_values: list[float] = []
        corrected_values: list[float] = []
        for _ in range(args.permutation_repeats):
            permuted = test_designs.copy()
            permuted[:, layer] = permuted[permutation_rng.permutation(test_indices.size), layer]
            permuted_prediction = _predict_designs(
                torch,
                model,
                permuted,
                x_mean,
                x_std,
                y_mean,
                y_std,
                device,
                args.evaluation_batch_size,
            )
            own_values.append(float(np.mean((permuted_prediction - test_label) ** 2)))
            corrected_values.append(float(np.mean((permuted_prediction - test_corrected) ** 2)))
        own_delta = float(np.mean(own_values) - baseline_own_mse)
        corrected_delta = float(np.mean(corrected_values) - baseline_corrected_mse)
        permutation_rows.append(
            [
                layer + 1,
                own_delta,
                own_delta / baseline_own_mse if baseline_own_mse > 0.0 else math.nan,
                corrected_delta,
                corrected_delta / baseline_corrected_mse if baseline_corrected_mse > 0.0 else math.nan,
            ]
        )

    sensitivity_rng = np.random.default_rng(args.seed + 12001)
    sensitivity_count = min(args.sensitivity_samples, test_indices.size)
    sensitivity_positions = np.sort(
        sensitivity_rng.choice(test_indices.size, sensitivity_count, replace=False)
    )
    base_designs = test_designs[sensitivity_positions].copy()
    perturbed_designs = base_designs.copy()
    perturbed_designs[:, -1] += args.last_layer_perturbation_nm
    base_prediction = prediction[sensitivity_positions]
    perturbed_prediction = _predict_designs(
        torch,
        model,
        perturbed_designs,
        x_mean,
        x_std,
        y_mean,
        y_std,
        device,
        args.evaluation_batch_size,
    )
    predicted_change = perturbed_prediction.astype(np.float64) - base_prediction
    true_base_label = _physics_label(args.label, wavelength, base_designs)
    true_perturbed_label = _physics_label(args.label, wavelength, perturbed_designs)
    true_label_change = true_perturbed_label - true_base_label
    true_corrected_base = _physics_label(
        "stage5_corrected_dispersive_power", wavelength, base_designs
    )
    true_corrected_perturbed = _physics_label(
        "stage5_corrected_dispersive_power", wavelength, perturbed_designs
    )
    true_corrected_change = true_corrected_perturbed - true_corrected_base
    sensitivity = {
        "samples": sensitivity_count,
        "perturbation_nm": args.last_layer_perturbation_nm,
        "model_predicted_change_rmse": float(np.sqrt(np.mean(predicted_change**2))),
        "training_physics_true_change_rmse": float(np.sqrt(np.mean(true_label_change**2))),
        "corrected_physics_true_change_rmse": float(np.sqrt(np.mean(true_corrected_change**2))),
        "model_change_error_vs_training_physics_rmse": float(
            np.sqrt(np.mean((predicted_change - true_label_change) ** 2))
        ),
        "model_change_error_vs_corrected_physics_rmse": float(
            np.sqrt(np.mean((predicted_change - true_corrected_change) ** 2))
        ),
    }

    _write_csv(
        output / "per_wavelength_rmse.csv",
        ["wavelength_nm", "rmse_vs_training_label", "rmse_vs_corrected_target"],
        [
            [float(wavelength[index]), per_wavelength_own[index], per_wavelength_corrected[index]]
            for index in range(wavelength.size)
        ],
    )
    _write_csv(
        output / "layer_permutation_importance.csv",
        [
            "layer_from_incident_side",
            "delta_mse_vs_training_label",
            "relative_delta_mse_vs_training_label",
            "delta_mse_vs_corrected_target",
            "relative_delta_mse_vs_corrected_target",
        ],
        permutation_rows,
    )
    np.savez_compressed(
        output / "test_error_arrays.npz",
        wavelength_nm=wavelength,
        rmse_vs_training_label=per_wavelength_own,
        rmse_vs_corrected_target=per_wavelength_corrected,
    )

    selected_counts = {
        "train": int(train_indices.size),
        "validation": int(validation_indices.size),
        "test": int(test_indices.size),
    }
    architecture = {
        "hidden_layers": args.hidden_layers,
        "hidden_width": args.hidden_width,
        "activation": "ReLU",
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    optimization = {
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "maximum_epochs": args.epochs,
        "patience": args.patience,
        "minimum_delta": args.minimum_delta,
        "deterministic_algorithms": args.deterministic,
    }
    protocol = {
        "architecture": architecture,
        "optimization": optimization,
        "selected_split_counts": selected_counts,
        "subset_seed_independent_of_training_seed": args.subset_seed,
        "evaluation_batch_size": args.evaluation_batch_size,
        "statistics_batch_size": args.statistics_batch_size,
        "permutation_repeats": args.permutation_repeats,
        "sensitivity_samples_requested": args.sensitivity_samples,
        "last_layer_perturbation_nm": args.last_layer_perturbation_nm,
    }
    protocol_sha256 = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    metrics = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "dataset": str(dataset.directory),
        "layers": dataset.layers,
        "samples": dataset.samples,
        "label": args.label,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "architecture": architecture,
        "optimization": optimization,
        "controlled_protocol": protocol,
        "controlled_protocol_sha256": protocol_sha256,
        "split_counts": {
            "available": {
                "train": int(available_train_indices.size),
                "validation": int(available_validation_indices.size),
                "test": int(available_test_indices.size),
            },
            "selected": selected_counts,
            "subset_seed_independent_of_training_seed": args.subset_seed,
        },
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_normalized_mse": best_validation,
        "test_rmse_vs_training_label": own_rmse,
        "test_rmse_vs_corrected_target": corrected_rmse,
        "label_definition_rmse_vs_corrected_target": label_rmse,
        "mse_decomposition": decomposition,
        "integrated_transmission_rmse_vs_training_label": float(
            np.sqrt(np.mean((integrated_prediction - integrated_label) ** 2))
        ),
        "integrated_transmission_rmse_vs_corrected_target": float(
            np.sqrt(np.mean((integrated_prediction - integrated_corrected) ** 2))
        ),
        "last_layer_sensitivity": sensitivity,
        "last_layer_permutation_importance": {
            "delta_mse_vs_training_label": permutation_rows[-1][1],
            "relative_delta_mse_vs_training_label": permutation_rows[-1][2],
            "delta_mse_vs_corrected_target": permutation_rows[-1][3],
            "relative_delta_mse_vs_corrected_target": permutation_rows[-1][4],
        },
        "source_hashes": {
            "thickness_nm.npy": sha256(dataset.directory / "thickness_nm.npy"),
            "split.npy": sha256(dataset.directory / "split.npy"),
            "training_label": sha256(training_path),
            "corrected_target_T.npy": sha256(dataset.directory / "T.npy"),
            "selected_split_index_content": _selected_indices_sha256(
                train_indices, validation_indices, test_indices
            ),
        },
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metrics_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--label", choices=LABEL_STAGES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--subset-seed", type=int, default=20260822)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:index")
    parser.add_argument("--hidden-layers", type=int, default=5)
    parser.add_argument("--hidden-width", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--evaluation-batch-size", type=int, default=4096)
    parser.add_argument("--statistics-batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--minimum-delta", type=float, default=1e-6)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=40000,
        help="fixed split cap; 0 uses every available training sample",
    )
    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=5000,
        help="fixed split cap; 0 uses every available validation sample",
    )
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=5000,
        help="fixed split cap; 0 uses every available test sample",
    )
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--sensitivity-samples", type=int, default=2000)
    parser.add_argument("--last-layer-perturbation-nm", type=float, default=1.0)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-paired", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    positive_integer_names = (
        "hidden_layers",
        "hidden_width",
        "batch_size",
        "evaluation_batch_size",
        "statistics_batch_size",
        "epochs",
        "patience",
        "permutation_repeats",
        "sensitivity_samples",
    )
    if any(getattr(args, name) < 1 for name in positive_integer_names) or args.workers < 0:
        parser.error("network, batch, epoch, patience, repeat, and sample settings must be positive")
    if min(
        args.max_train_samples,
        args.max_validation_samples,
        args.max_test_samples,
    ) < 0:
        parser.error("split caps must be non-negative; use 0 for no cap")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0 or args.minimum_delta < 0.0:
        parser.error("invalid optimization setting")
    if args.seed < 0 or args.subset_seed < 0:
        parser.error("seed and subset-seed must be non-negative")
    if args.last_layer_perturbation_nm <= 0.0:
        parser.error("last-layer-perturbation-nm must be positive")
    return args


def main() -> None:
    print(train(parse_args()))


if __name__ == "__main__":
    main()
