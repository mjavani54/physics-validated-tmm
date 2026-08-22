"""Validated normal-incidence transfer-matrix calculations for thin films.

The implementation uses the characteristic-matrix formulation for coherent,
isotropic, non-magnetic layers.  Refractive indices use the convention
``N = n - 1j*k`` with non-negative extinction coefficient ``k``.

All public functions use nanometres for wavelength and thickness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Spectrum:
    """Power coefficients and complex field amplitudes."""

    wavelength_nm: np.ndarray
    R: np.ndarray
    T: np.ndarray
    A: np.ndarray
    r: np.ndarray
    t: np.ndarray


def _as_wavelength_vector(wavelength_nm: Sequence[float] | np.ndarray) -> np.ndarray:
    wavelength = np.asarray(wavelength_nm, dtype=float)
    if wavelength.ndim != 1 or wavelength.size == 0:
        raise ValueError("wavelength_nm must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(wavelength)) or np.any(wavelength <= 0.0):
        raise ValueError("wavelength_nm must contain finite positive values")
    return wavelength


def _broadcast_layer_indices(
    layer_n: Sequence[complex] | np.ndarray,
    n_layers: int,
    n_wavelengths: int,
) -> np.ndarray:
    indices = np.asarray(layer_n, dtype=complex)
    if indices.ndim == 1:
        if indices.size != n_layers:
            raise ValueError("one refractive index is required for each layer")
        indices = np.repeat(indices[:, None], n_wavelengths, axis=1)
    elif indices.ndim == 2:
        if indices.shape != (n_layers, n_wavelengths):
            raise ValueError(
                "dispersive layer_n must have shape (n_layers, n_wavelengths)"
            )
    else:
        raise ValueError("layer_n must be one- or two-dimensional")

    if not np.all(np.isfinite(indices.real)) or not np.all(np.isfinite(indices.imag)):
        raise ValueError("layer_n contains non-finite values")
    if np.any(indices.real <= 0.0):
        raise ValueError("the real part of every refractive index must be positive")
    if np.any(indices.imag > 1e-12):
        raise ValueError(
            "use the passive-medium convention N=n-1j*k, so Im(N) must be <= 0"
        )
    return indices


def coherent_normal_incidence(
    wavelength_nm: Sequence[float] | np.ndarray,
    thickness_nm: Sequence[float] | np.ndarray,
    layer_n: Sequence[complex] | np.ndarray,
    *,
    n_incident: float = 1.0,
    n_substrate: float = 1.0,
) -> Spectrum:
    """Return coherent normal-incidence ``R``, ``T``, and ``A``.

    ``layer_n`` may contain one complex index per layer or a matrix with shape
    ``(n_layers, n_wavelengths)`` for dispersive layers.  Incident and exit
    media must be real, positive, and lossless.  For the thesis geometry both
    are one (air).
    """

    wavelength = _as_wavelength_vector(wavelength_nm)
    thickness = np.asarray(thickness_nm, dtype=float)
    if thickness.ndim != 1:
        raise ValueError("thickness_nm must be one-dimensional")
    if not np.all(np.isfinite(thickness)) or np.any(thickness < 0.0):
        raise ValueError("thickness_nm must contain finite non-negative values")
    if not np.isfinite(n_incident) or not np.isfinite(n_substrate):
        raise ValueError("incident and substrate indices must be finite")
    if n_incident <= 0.0 or n_substrate <= 0.0:
        raise ValueError("incident and substrate indices must be positive")

    n_layers = thickness.size
    indices = _broadcast_layer_indices(layer_n, n_layers, wavelength.size)

    m00 = np.ones(wavelength.size, dtype=complex)
    m01 = np.zeros(wavelength.size, dtype=complex)
    m10 = np.zeros(wavelength.size, dtype=complex)
    m11 = np.ones(wavelength.size, dtype=complex)

    for layer in range(n_layers):
        index = indices[layer]
        phase = 2.0 * np.pi * index * thickness[layer] / wavelength
        cosine = np.cos(phase)
        sine = np.sin(phase)
        l00 = cosine
        l01 = 1j * sine / index
        l10 = 1j * index * sine
        l11 = cosine

        n00 = m00 * l00 + m01 * l10
        n01 = m00 * l01 + m01 * l11
        n10 = m10 * l00 + m11 * l10
        n11 = m10 * l01 + m11 * l11
        m00, m01, m10, m11 = n00, n01, n10, n11

    optical_b = m00 + n_substrate * m01
    optical_c = m10 + n_substrate * m11
    denominator = n_incident * optical_b + optical_c
    r = (n_incident * optical_b - optical_c) / denominator
    t = 2.0 * n_incident / denominator

    reflectance = np.abs(r) ** 2
    transmittance = (n_substrate / n_incident) * np.abs(t) ** 2
    absorptance = 1.0 - reflectance - transmittance

    return Spectrum(
        wavelength_nm=wavelength.copy(),
        R=np.real_if_close(reflectance).real,
        T=np.real_if_close(transmittance).real,
        A=np.real_if_close(absorptance).real,
        r=r,
        t=t,
    )


def batch_coherent_normal_incidence(
    wavelength_nm: Sequence[float] | np.ndarray,
    thickness_nm: np.ndarray,
    layer_n: Sequence[complex] | np.ndarray,
    *,
    n_incident: float = 1.0,
    n_substrate: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized spectra for a batch of thickness vectors.

    Parameters
    ----------
    thickness_nm:
        Array with shape ``(n_samples, n_layers)``.

    Returns
    -------
    R, T, A:
        Arrays with shape ``(n_samples, n_wavelengths)``.
    """

    wavelength = _as_wavelength_vector(wavelength_nm)
    thickness = np.asarray(thickness_nm, dtype=float)
    if thickness.ndim != 2:
        raise ValueError("thickness_nm must have shape (n_samples, n_layers)")
    if not np.all(np.isfinite(thickness)) or np.any(thickness < 0.0):
        raise ValueError("thickness_nm must contain finite non-negative values")
    if n_incident <= 0.0 or n_substrate <= 0.0:
        raise ValueError("incident and substrate indices must be positive")

    n_samples, n_layers = thickness.shape
    indices = _broadcast_layer_indices(layer_n, n_layers, wavelength.size)
    shape = (n_samples, wavelength.size)
    m00 = np.ones(shape, dtype=complex)
    m01 = np.zeros(shape, dtype=complex)
    m10 = np.zeros(shape, dtype=complex)
    m11 = np.ones(shape, dtype=complex)

    for layer in range(n_layers):
        index = indices[layer][None, :]
        phase = (
            2.0
            * np.pi
            * thickness[:, layer, None]
            * index
            / wavelength[None, :]
        )
        cosine = np.cos(phase)
        sine = np.sin(phase)
        l01 = 1j * sine / index
        l10 = 1j * index * sine

        n00 = m00 * cosine + m01 * l10
        n01 = m00 * l01 + m01 * cosine
        n10 = m10 * cosine + m11 * l10
        n11 = m10 * l01 + m11 * cosine
        m00, m01, m10, m11 = n00, n01, n10, n11

    optical_b = m00 + n_substrate * m01
    optical_c = m10 + n_substrate * m11
    denominator = n_incident * optical_b + optical_c
    r = (n_incident * optical_b - optical_c) / denominator
    t = 2.0 * n_incident / denominator
    reflectance = (np.abs(r) ** 2).real
    transmittance = ((n_substrate / n_incident) * np.abs(t) ** 2).real
    absorptance = 1.0 - reflectance - transmittance
    return reflectance, transmittance, absorptance


def recursive_reflectance(
    wavelength_nm: Sequence[float] | np.ndarray,
    thickness_nm: Sequence[float] | np.ndarray,
    layer_n: Sequence[float] | np.ndarray,
    *,
    n_incident: float = 1.0,
    n_substrate: float = 1.0,
) -> np.ndarray:
    """Independent lossless Fresnel recursion used as a cross-check.

    This calculation intentionally uses a different formulation from the
    characteristic-matrix solver.  It returns power reflectance only and
    accepts real indices.
    """

    wavelength = _as_wavelength_vector(wavelength_nm)
    thickness = np.asarray(thickness_nm, dtype=float)
    if thickness.ndim != 1:
        raise ValueError("thickness_nm must be one-dimensional")

    indices = np.asarray(layer_n, dtype=float)
    if indices.ndim == 1:
        if indices.size != thickness.size:
            raise ValueError("one refractive index is required for each layer")
        indices = np.repeat(indices[:, None], wavelength.size, axis=1)
    elif indices.shape != (thickness.size, wavelength.size):
        raise ValueError("layer_n has an incompatible shape")
    if np.any(indices <= 0.0) or not np.all(np.isfinite(indices)):
        raise ValueError("recursive_reflectance requires finite positive real indices")

    if thickness.size == 0:
        amplitude = (n_incident - n_substrate) / (n_incident + n_substrate)
        return np.full(wavelength.size, amplitude**2, dtype=float)

    lower_index = np.full(wavelength.size, n_substrate, dtype=float)
    effective = (indices[-1] - lower_index) / (indices[-1] + lower_index)
    for interface in range(thickness.size - 1, -1, -1):
        film_index = indices[interface]
        upper_index = (
            np.full(wavelength.size, n_incident, dtype=float)
            if interface == 0
            else indices[interface - 1]
        )
        interface_r = (upper_index - film_index) / (upper_index + film_index)
        phase = 2.0 * np.pi * film_index * thickness[interface] / wavelength
        propagation = np.exp(2j * phase)
        effective = (interface_r + effective * propagation) / (
            1.0 + interface_r * effective * propagation
        )
    return np.abs(effective) ** 2
