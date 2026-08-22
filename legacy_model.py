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
