"""Faithful normal-incidence emulation of the uploaded 2020 MATLAB model.

This module exists only for regression and error decomposition.  It is not a
recommended physical solver: the final thickness is unused and the final
layer is treated as a semi-infinite exit medium.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LegacySpectrum:
    amplitude: np.ndarray
    amplitude_squared: np.ndarray
    flux_normalized_power: np.ndarray
    r_amplitude: np.ndarray
    t_amplitude: np.ndarray


@dataclass(frozen=True)
class LegacyBatchSpectrum:
    """Legacy responses for a samples-by-wavelength batch."""

    amplitude: np.ndarray
    amplitude_squared: np.ndarray
    flux_normalized_power: np.ndarray


def alternating_legacy_permittivity(n_layers: int) -> np.ndarray:
    if n_layers < 1:
        raise ValueError("n_layers must be positive")
    return np.array(
        [1.46 if layer % 2 == 0 else 5.913 for layer in range(n_layers)],
        dtype=float,
    )


def uploaded_matlab_normal_incidence(
    wavelength_nm: np.ndarray,
    thickness_nm: np.ndarray,
    epsilon_r: np.ndarray | None = None,
) -> LegacySpectrum:
    """Emulate ``calculate_device`` from ``multlayer_metamat_generation_old.m``."""

    wavelength = np.asarray(wavelength_nm, dtype=float)
    thickness = np.asarray(thickness_nm, dtype=float)
    if wavelength.ndim != 1 or wavelength.size == 0 or np.any(wavelength <= 0.0):
        raise ValueError("wavelength_nm must be a positive one-dimensional array")
    if thickness.ndim != 1 or thickness.size < 1 or np.any(thickness < 0.0):
        raise ValueError("thickness_nm must be a non-empty non-negative vector")
    if epsilon_r is None:
        epsilon = alternating_legacy_permittivity(thickness.size)
    else:
        epsilon = np.asarray(epsilon_r, dtype=float)
        if epsilon.shape != thickness.shape or np.any(epsilon <= 0.0):
            raise ValueError("epsilon_r must contain one positive value per layer")

    index = np.sqrt(epsilon)
    impedance = 1.0 / index
    rho = np.empty(thickness.size, dtype=float)
    rho[0] = (impedance[0] - 1.0) / (impedance[0] + 1.0)
    if thickness.size > 1:
        rho[1:] = (impedance[1:] - impedance[:-1]) / (
            impedance[1:] + impedance[:-1]
        )
    tau = 1.0 + rho

    r_result = np.empty(wavelength.size, dtype=complex)
    t_result = np.empty(wavelength.size, dtype=complex)
    for spectral_index, current_wavelength in enumerate(wavelength):
        total = np.eye(2, dtype=complex)
        for layer in range(thickness.size - 1):
            phase = 2.0 * np.pi * index[layer] * thickness[layer] / current_wavelength
            forward = np.exp(1j * phase)
            backward = np.exp(-1j * phase)
            wave = np.array(
                [
                    [forward, rho[layer] * backward],
                    [rho[layer] * forward, backward],
                ],
                dtype=complex,
            ) / tau[layer]
            total = total @ wave
        final_interface = np.array(
            [[1.0, rho[-1]], [rho[-1], 1.0]], dtype=complex
        ) / tau[-1]
        total = total @ final_interface
        r_result[spectral_index] = total[1, 0] / total[0, 0]
        t_result[spectral_index] = 1.0 / total[0, 0]

    amplitude = np.abs(t_result)
    amplitude_squared = amplitude**2
    flux_power = index[-1] * amplitude_squared
    return LegacySpectrum(
        amplitude=amplitude,
        amplitude_squared=amplitude_squared,
        flux_normalized_power=flux_power,
        r_amplitude=r_result,
        t_amplitude=t_result,
    )


def batch_uploaded_matlab_normal_incidence(
    wavelength_nm: np.ndarray,
    thickness_nm: np.ndarray,
    epsilon_r: np.ndarray | None = None,
) -> LegacyBatchSpectrum:
    """Vectorized emulation of the uploaded MATLAB model.

    ``thickness_nm`` has shape ``(samples, layers)``.  The calculation is
    algebraically identical to :func:`uploaded_matlab_normal_incidence`,
    including its physically incorrect omission of the final thickness.
    """

    wavelength = np.asarray(wavelength_nm, dtype=float)
    thickness = np.asarray(thickness_nm, dtype=float)
    if wavelength.ndim != 1 or wavelength.size == 0 or np.any(wavelength <= 0.0):
        raise ValueError("wavelength_nm must be a positive one-dimensional array")
    if thickness.ndim != 2 or thickness.shape[1] < 1:
        raise ValueError("thickness_nm must have shape (samples, layers)")
    if not np.all(np.isfinite(thickness)) or np.any(thickness < 0.0):
        raise ValueError("thickness_nm must contain finite non-negative values")
    n_samples, n_layers = thickness.shape
    if epsilon_r is None:
        epsilon = alternating_legacy_permittivity(n_layers)
    else:
        epsilon = np.asarray(epsilon_r, dtype=float)
        if epsilon.shape != (n_layers,) or np.any(epsilon <= 0.0):
            raise ValueError("epsilon_r must contain one positive value per layer")

    index = np.sqrt(epsilon)
    impedance = 1.0 / index
    rho = np.empty(n_layers, dtype=float)
    rho[0] = (impedance[0] - 1.0) / (impedance[0] + 1.0)
    if n_layers > 1:
        rho[1:] = (impedance[1:] - impedance[:-1]) / (
            impedance[1:] + impedance[:-1]
        )
    tau = 1.0 + rho

    shape = (n_samples, wavelength.size)
    m00 = np.ones(shape, dtype=complex)
    m01 = np.zeros(shape, dtype=complex)
    m10 = np.zeros(shape, dtype=complex)
    m11 = np.ones(shape, dtype=complex)
    for layer in range(n_layers - 1):
        phase = (
            2.0
            * np.pi
            * index[layer]
            * thickness[:, layer, None]
            / wavelength[None, :]
        )
        forward = np.exp(1j * phase)
        backward = np.exp(-1j * phase)
        l00 = forward / tau[layer]
        l01 = rho[layer] * backward / tau[layer]
        l10 = rho[layer] * forward / tau[layer]
        l11 = backward / tau[layer]
        n00 = m00 * l00 + m01 * l10
        n01 = m00 * l01 + m01 * l11
        n10 = m10 * l00 + m11 * l10
        n11 = m10 * l01 + m11 * l11
        m00, m01, m10, m11 = n00, n01, n10, n11

    final00 = 1.0 / tau[-1]
    final01 = rho[-1] / tau[-1]
    n00 = m00 * final00 + m01 * final01
    n01 = m00 * final01 + m01 * final00
    n10 = m10 * final00 + m11 * final01
    n11 = m10 * final01 + m11 * final00
    m00, m01, m10, m11 = n00, n01, n10, n11

    amplitude = np.abs(1.0 / m00)
    amplitude_squared = amplitude**2
    return LegacyBatchSpectrum(
        amplitude=amplitude,
        amplitude_squared=amplitude_squared,
        flux_normalized_power=index[-1] * amplitude_squared,
    )
