"""Traceable optical-property models used by the corrected benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np


MALITSON_DOI = "10.1364/JOSA.55.001205"
DEVORE_DOI = "10.1364/JOSA.41.000416"


def _validate_range(
    wavelength_nm: np.ndarray,
    minimum_nm: float,
    maximum_nm: float,
    model_name: str,
) -> np.ndarray:
    wavelength = np.asarray(wavelength_nm, dtype=float)
    if wavelength.ndim != 1 or wavelength.size == 0:
        raise ValueError("wavelength_nm must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(wavelength)):
        raise ValueError("wavelength_nm contains non-finite values")
    if wavelength.min() < minimum_nm or wavelength.max() > maximum_nm:
        raise ValueError(
            f"{model_name} is valid only from {minimum_nm:g} to {maximum_nm:g} nm; "
            "supply measured optical constants instead of extrapolating"
        )
    return wavelength


def n_sio2_malitson(wavelength_nm: np.ndarray) -> np.ndarray:
    """Fused-silica index from Malitson (1965), 210–3710 nm, 20 °C."""

    wavelength = _validate_range(
        wavelength_nm, 210.0, 3710.0, "Malitson fused-silica model"
    )
    wavelength_um = wavelength / 1000.0
    squared = wavelength_um**2
    n_squared = (
        1.0
        + 0.6961663 * squared / (squared - 0.0684043**2)
        + 0.4079426 * squared / (squared - 0.1162414**2)
        + 0.8974794 * squared / (squared - 9.896161**2)
    )
    return np.sqrt(n_squared)


def n_tio2_devore_ordinary(wavelength_nm: np.ndarray) -> np.ndarray:
    """Ordinary-ray rutile TiO2 index from DeVore (1951), 430–1530 nm.

    The model describes bulk rutile at room temperature.  It is an explicit
    idealized benchmark assumption, not a substitute for optical constants of
    a fabricated amorphous or polycrystalline thin film.
    """

    wavelength = _validate_range(
        wavelength_nm, 430.0, 1530.0, "DeVore ordinary-ray rutile model"
    )
    wavelength_um = wavelength / 1000.0
    n_squared = 5.913 + 0.2441 / (wavelength_um**2 - 0.0803)
    return np.sqrt(n_squared)


def alternating_indices(
    wavelength_nm: np.ndarray,
    n_layers: int,
    *,
    model: str = "dispersive",
    start_material: str = "SiO2",
) -> tuple[np.ndarray, list[str]]:
    """Return a ``(layers, wavelengths)`` index matrix and material labels."""

    if n_layers < 1:
        raise ValueError("n_layers must be positive")
    if start_material not in {"SiO2", "TiO2"}:
        raise ValueError("start_material must be 'SiO2' or 'TiO2'")

    wavelength = np.asarray(wavelength_nm, dtype=float)
    if model == "dispersive":
        sio2 = n_sio2_malitson(wavelength)
        tio2 = n_tio2_devore_ordinary(wavelength)
    elif model == "corrected_constant":
        sio2 = np.full(wavelength.size, 1.46, dtype=float)
        tio2 = np.full(wavelength.size, np.sqrt(5.913), dtype=float)
    elif model == "legacy_permittivity":
        sio2 = np.full(wavelength.size, np.sqrt(1.46), dtype=float)
        tio2 = np.full(wavelength.size, np.sqrt(5.913), dtype=float)
    else:
        raise ValueError(
            "model must be 'dispersive', 'corrected_constant', or "
            "'legacy_permittivity'"
        )

    labels: list[str] = []
    rows: list[np.ndarray] = []
    for layer in range(n_layers):
        use_sio2 = (layer % 2 == 0) == (start_material == "SiO2")
        labels.append("SiO2" if use_sio2 else "TiO2")
        rows.append(sio2 if use_sio2 else tio2)
    return np.stack(rows, axis=0), labels


def load_nk_table(
    path: str | Path,
    wavelength_nm: np.ndarray,
    *,
    delimiter: str = ",",
) -> np.ndarray:
    """Interpolate a measured ``wavelength_nm,n,k`` table without extrapolation.

    The returned complex index follows the solver convention ``n - 1j*k``.
    Header lines beginning with ``#`` are ignored.
    """

    target = np.asarray(wavelength_nm, dtype=float)
    table = np.loadtxt(path, delimiter=delimiter, comments="#", ndmin=2)
    if table.shape[1] != 3:
        raise ValueError("the optical-constant table must have three columns: nm,n,k")
    source_wavelength, source_n, source_k = table.T
    order = np.argsort(source_wavelength)
    source_wavelength = source_wavelength[order]
    source_n = source_n[order]
    source_k = source_k[order]
    if np.any(np.diff(source_wavelength) <= 0.0):
        raise ValueError("table wavelengths must be unique")
    if target.min() < source_wavelength[0] or target.max() > source_wavelength[-1]:
        raise ValueError("requested wavelengths extend beyond the measured n,k table")
    if np.any(source_n <= 0.0) or np.any(source_k < 0.0):
        raise ValueError("table requires n>0 and k>=0")
    n_interp = np.interp(target, source_wavelength, source_n)
    k_interp = np.interp(target, source_wavelength, source_k)
    return n_interp - 1j * k_interp
