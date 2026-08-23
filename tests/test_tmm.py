from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from legacy_model import (
    batch_uploaded_matlab_normal_incidence,
    uploaded_matlab_normal_incidence,
)
from materials import alternating_indices, n_sio2_malitson, n_tio2_devore_ordinary
from validated_tmm import (
    batch_coherent_normal_incidence,
    coherent_normal_incidence,
    recursive_reflectance,
)


class AnalyticTests(unittest.TestCase):
    def test_empty_air_stack(self) -> None:
        result = coherent_normal_incidence([500.0, 600.0], [], [])
        np.testing.assert_allclose(result.R, 0.0, atol=1e-15)
        np.testing.assert_allclose(result.T, 1.0, atol=1e-15)
        np.testing.assert_allclose(result.A, 0.0, atol=1e-15)

    def test_bare_air_glass_interface(self) -> None:
        result = coherent_normal_incidence(
            [550.0], [], [], n_incident=1.0, n_substrate=1.5
        )
        expected_r = ((1.0 - 1.5) / (1.0 + 1.5)) ** 2
        self.assertAlmostEqual(result.R[0], expected_r, places=14)
        self.assertAlmostEqual(result.T[0], 1.0 - expected_r, places=14)

    def test_quarter_wave_antireflection_layer(self) -> None:
        design_wavelength = 550.0
        n_incident = 1.0
        n_substrate = 2.25
        n_film = np.sqrt(n_incident * n_substrate)
        thickness = design_wavelength / (4.0 * n_film)
        result = coherent_normal_incidence(
            [design_wavelength],
            [thickness],
            [n_film],
            n_incident=n_incident,
            n_substrate=n_substrate,
        )
        self.assertLess(result.R[0], 1e-28)
        self.assertAlmostEqual(result.T[0], 1.0, places=14)


class NumericalCrossChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.wavelength = np.linspace(430.0, 700.0, 271)
        self.thickness = np.array([34.5, 61.2, 47.8, 69.1, 52.0, 38.4])
        self.indices, _ = alternating_indices(
            self.wavelength, self.thickness.size, model="dispersive"
        )

    def test_characteristic_matrix_matches_fresnel_recursion(self) -> None:
        matrix = coherent_normal_incidence(
            self.wavelength, self.thickness, self.indices
        )
        recursive = recursive_reflectance(
            self.wavelength, self.thickness, self.indices
        )
        np.testing.assert_allclose(matrix.R, recursive, rtol=2e-13, atol=2e-14)

    def test_lossless_energy_conservation(self) -> None:
        result = coherent_normal_incidence(
            self.wavelength, self.thickness, self.indices
        )
        np.testing.assert_allclose(result.R + result.T, 1.0, atol=2e-14)
        np.testing.assert_allclose(result.A, 0.0, atol=2e-14)

    def test_batch_matches_scalar(self) -> None:
        batch = np.stack([self.thickness, self.thickness + 0.7])
        batch_r, batch_t, batch_a = batch_coherent_normal_incidence(
            self.wavelength, batch, self.indices
        )
        for sample in range(batch.shape[0]):
            scalar = coherent_normal_incidence(
                self.wavelength, batch[sample], self.indices
            )
            np.testing.assert_allclose(batch_r[sample], scalar.R, atol=2e-14)
            np.testing.assert_allclose(batch_t[sample], scalar.T, atol=2e-14)
            np.testing.assert_allclose(batch_a[sample], scalar.A, atol=2e-14)

    def test_legacy_batch_matches_scalar(self) -> None:
        batch = np.stack([self.thickness, self.thickness + 0.7])
        vectorized = batch_uploaded_matlab_normal_incidence(self.wavelength, batch)
        for sample in range(batch.shape[0]):
            scalar = uploaded_matlab_normal_incidence(self.wavelength, batch[sample])
            np.testing.assert_allclose(
                vectorized.amplitude[sample], scalar.amplitude, rtol=2e-14, atol=2e-14
            )
            np.testing.assert_allclose(
                vectorized.amplitude_squared[sample],
                scalar.amplitude_squared,
                rtol=2e-14,
                atol=2e-14,
            )
            np.testing.assert_allclose(
                vectorized.flux_normalized_power[sample],
                scalar.flux_normalized_power,
                rtol=2e-14,
                atol=2e-14,
            )

    def test_absorbing_film_has_positive_absorptance(self) -> None:
        result = coherent_normal_incidence(
            self.wavelength, [50.0], [2.2 - 0.08j]
        )
        self.assertGreater(float(np.min(result.A)), 0.0)
        self.assertLessEqual(float(np.max(result.R + result.T)), 1.0 + 1e-14)

    def test_legacy_last_layer_is_inert_but_corrected_layer_is_active(self) -> None:
        changed = self.thickness.copy()
        changed[-1] += 1.0
        legacy_a = uploaded_matlab_normal_incidence(self.wavelength, self.thickness)
        legacy_b = uploaded_matlab_normal_incidence(self.wavelength, changed)
        np.testing.assert_array_equal(legacy_a.amplitude, legacy_b.amplitude)

        corrected_a = coherent_normal_incidence(
            self.wavelength, self.thickness, self.indices
        )
        corrected_b = coherent_normal_incidence(
            self.wavelength, changed, self.indices
        )
        self.assertGreater(float(np.sqrt(np.mean((corrected_a.T - corrected_b.T) ** 2))), 1e-6)


class MaterialModelTests(unittest.TestCase):
    def test_malitson_reference_value(self) -> None:
        self.assertAlmostEqual(n_sio2_malitson(np.array([589.262]))[0], 1.458404, places=6)

    def test_devore_range_is_enforced(self) -> None:
        with self.assertRaises(ValueError):
            n_tio2_devore_ordinary(np.array([400.0, 500.0]))


if __name__ == "__main__":
    unittest.main()
