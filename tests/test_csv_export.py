from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from csv_export import export_dataset_csv


class CsvExportTests(unittest.TestCase):
    def test_chunked_exports_round_trip(self) -> None:
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            arrays = {
                "thickness_nm.npy": rng.uniform(30.0, 70.0, size=(7, 4)).astype(np.float32),
                "R.npy": rng.uniform(0.0, 1.0, size=(7, 5)).astype(np.float32),
                "T.npy": rng.uniform(0.0, 1.0, size=(7, 5)).astype(np.float32),
                "wavelength_nm.npy": np.arange(430.0, 435.0),
                "split.npy": np.array([0, 0, 0, 0, 1, 2, 2], dtype=np.uint8),
            }
            for name, array in arrays.items():
                np.save(output / name, array)
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = export_dataset_csv(output, chunk_size=3)

            mappings = {
                "design_parameters_nm.csv": "thickness_nm.npy",
                "reflection.csv": "R.npy",
                "transmission.csv": "T.npy",
                "wavelength_nm.csv": "wavelength_nm.npy",
                "split.csv": "split.npy",
            }
            for csv_name, npy_name in mappings.items():
                loaded = np.loadtxt(output / csv_name, delimiter=",")
                np.testing.assert_allclose(loaded, arrays[npy_name], rtol=2e-8, atol=2e-8)
                self.assertEqual(manifest[csv_name]["shape"], list(arrays[npy_name].shape))
                self.assertEqual(len(manifest[csv_name]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
