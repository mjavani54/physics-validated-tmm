from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from generate_dataset import _load_source_designs


class SourceDesignTests(unittest.TestCase):
    def test_legacy_csv_is_transposed_converted_and_seeded(self) -> None:
        legacy_metres = np.arange(8 * 12, dtype=float).reshape(8, 12) * 1e-12 + 30e-9
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "designs.csv"
            np.savetxt(path, legacy_metres, delimiter=",")
            selected, indices = _load_source_designs(
                path,
                csv_orientation="columns_are_samples",
                layers=8,
                samples=5,
                rng=np.random.default_rng(11),
            )
        self.assertEqual(selected.shape, (5, 8))
        self.assertEqual(indices.shape, (5,))
        np.testing.assert_allclose(
            selected,
            legacy_metres.T[indices] * 1e9,
            rtol=2e-7,
            atol=2e-6,
        )

    def test_layer_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "designs.npy"
            np.save(path, np.ones((10, 7), dtype=float) * 50.0)
            with self.assertRaises(ValueError):
                _load_source_designs(
                    path,
                    csv_orientation="rows_are_samples",
                    layers=8,
                    samples=5,
                    rng=np.random.default_rng(1),
                )


if __name__ == "__main__":
    unittest.main()
