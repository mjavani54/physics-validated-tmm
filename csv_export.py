"""Chunked CSV export for generated TMM datasets."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_array_csv(
    source_path: Path,
    destination_path: Path,
    *,
    chunk_size: int,
    fmt: str,
) -> None:
    """Write a NumPy array to CSV without loading the full array into RAM."""

    array = np.load(source_path, mmap_mode="r", allow_pickle=False)
    temporary_path = destination_path.with_name(destination_path.name + ".tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    with temporary_path.open("w", encoding="utf-8", newline="") as stream:
        if array.ndim == 1:
            np.savetxt(stream, np.asarray(array), delimiter=",", fmt=fmt)
        elif array.ndim == 2:
            for start in range(0, array.shape[0], chunk_size):
                stop = min(start + chunk_size, array.shape[0])
                np.savetxt(
                    stream,
                    np.asarray(array[start:stop]),
                    delimiter=",",
                    fmt=fmt,
                )
        else:
            raise ValueError(f"cannot export {source_path.name}: expected a 1D or 2D array")
    temporary_path.replace(destination_path)


def export_dataset_csv(
    output: Path,
    *,
    chunk_size: int = 2048,
) -> dict[str, dict[str, object]]:
    """Export design, reflection, transmission, wavelength, and split CSV files.

    Two-dimensional CSV files use the standard machine-learning orientation:
    samples are rows, while layers or wavelengths are columns.  Files contain
    numeric values only; wavelength coordinates are stored separately.
    """

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    specifications = (
        ("thickness_nm.npy", "design_parameters_nm.csv", "%.9g"),
        ("R.npy", "reflection.csv", "%.9g"),
        ("T.npy", "transmission.csv", "%.9g"),
        ("wavelength_nm.npy", "wavelength_nm.csv", "%.12g"),
        ("split.npy", "split.csv", "%d"),
    )
    manifest: dict[str, dict[str, object]] = {}
    for source_name, destination_name, fmt in specifications:
        source_path = output / source_name
        destination_path = output / destination_name
        if not source_path.exists():
            raise FileNotFoundError(f"required source array is missing: {source_path}")
        print(f"Exporting {destination_name} ...", flush=True)
        _write_array_csv(
            source_path,
            destination_path,
            chunk_size=chunk_size,
            fmt=fmt,
        )
        source = np.load(source_path, mmap_mode="r", allow_pickle=False)
        manifest[destination_name] = {
            "source": source_name,
            "shape": list(source.shape),
            "orientation": (
                "samples_by_columns" if source.ndim == 2 else "one_value_per_row"
            ),
            "header": False,
            "sha256": _sha256(destination_path),
            "size_bytes": destination_path.stat().st_size,
        }
    return manifest
