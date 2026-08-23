from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from analyze_multilayer_study import ALL_METRICS, analyze


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "maximum": float(np.max(values)),
    }


def _write_synthetic_dataset(root: Path, layers: int, seed: int) -> Path:
    directory = root / f"corrected_random_N{layers:02d}_40samples_d30to70nm"
    decomposition_directory = directory / "decomposition"
    decomposition_directory.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.01, 0.3, size=(20, len(ALL_METRICS)))
    values[:, ALL_METRICS.index("legacy_last_layer_effect")] = 0.0

    metadata = {
        "geometry": "air-(finite multilayer)-air",
        "incidence": "normal",
        "coherence": "coherent",
        "n_incident": 1.0,
        "n_substrate": 1.0,
        "layers": layers,
        "layer_materials_from_incident_side": [
            "SiO2" if index % 2 == 0 else "TiO2" for index in range(layers)
        ],
        "samples": 40,
        "thickness_source": "generated_independent_uniform",
        "thickness_min_nm": 30.1,
        "thickness_max_nm": 69.9,
        "wavelength_min_nm": 430.0,
        "wavelength_max_nm": 700.0,
        "wavelength_step_nm": 1.0,
        "material_model": "dispersive",
        "seed": 20260820,
    }
    workflow = {"maximum_stored_energy_residual": 2.98e-8}
    incremental = {
        metric: _distribution(values[:, index])
        for index, metric in enumerate(ALL_METRICS[:5])
    }
    cumulative = {
        metric: _distribution(values[:, index])
        for index, metric in enumerate(ALL_METRICS[5:7], start=5)
    }
    decomposition = {
        "samples_analyzed": values.shape[0],
        "layers": layers,
        "incremental_corrections": incremental,
        "cumulative_error": cumulative,
        "legacy_last_layer_effect": _distribution(values[:, 7]),
        "corrected_last_layer_effect": _distribution(values[:, 8]),
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "workflow_summary.json").write_text(
        json.dumps(workflow), encoding="utf-8"
    )
    (decomposition_directory / "error_decomposition_summary.json").write_text(
        json.dumps(decomposition), encoding="utf-8"
    )
    with (
        decomposition_directory / "error_decomposition_per_sample.csv"
    ).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", *ALL_METRICS])
        for sample, row in enumerate(values):
            writer.writerow([sample, *row])
    return directory


class MultilayerAnalysisTests(unittest.TestCase):
    def _args(self, root: Path, output: Path, expected: list[int]) -> argparse.Namespace:
        return argparse.Namespace(
            root=root,
            datasets=None,
            expected_layers=expected,
            output=output,
            bootstrap_replicates=100,
            bootstrap_blocks=4,
            confidence=0.95,
            seed=7,
            no_figures=True,
            allow_mixed_parity=False,
            archive=True,
            overwrite=False,
        )

    def test_cross_layer_outputs_and_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_synthetic_dataset(root, 8, 1)
            _write_synthetic_dataset(root, 10, 2)
            output = root / "analysis"
            analyze(self._args(root, output, [8, 10]))
            self.assertTrue((output / "dataset_audit.csv").is_file())
            self.assertTrue((output / "cross_layer_metric_summary.csv").is_file())
            self.assertTrue((output / "cross_layer_trends.csv").is_file())
            self.assertTrue((output / "paper_tables.md").is_file())
            self.assertTrue((root / "analysis.zip").is_file())
            summary = json.loads(
                (output / "cross_layer_analysis_summary.json").read_text()
            )
            self.assertEqual(summary["layer_counts"], [8, 10])
            self.assertEqual(summary["dataset_count"], 2)

    def test_expected_layer_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_synthetic_dataset(root, 8, 1)
            with self.assertRaises(ValueError):
                analyze(self._args(root, root / "analysis", [8, 10]))

    def test_mixed_parity_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_synthetic_dataset(root, 8, 1)
            _write_synthetic_dataset(root, 9, 2)
            with self.assertRaisesRegex(ValueError, "mixed even/odd"):
                analyze(self._args(root, root / "analysis", [8, 9]))


if __name__ == "__main__":
    unittest.main()
