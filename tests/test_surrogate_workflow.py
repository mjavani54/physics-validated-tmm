from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from aggregate_surrogate_results import aggregate, parse_args as parse_aggregate_args
from materials import alternating_indices
from prepare_surrogate_labels import GENERATED_STAGES, prepare_dataset_labels
from run_surrogate_matrix import parse_args as parse_matrix_args
from run_surrogate_matrix import run_matrix
from surrogate_common import inspect_dataset, mse_decomposition
from train_surrogate import _fixed_subset, _integrated_response
from validated_tmm import batch_coherent_normal_incidence


def _write_dataset(root: Path, layers: int = 4, samples: int = 12) -> Path:
    directory = root / f"corrected_random_N{layers:02d}_{samples}samples_d30to70nm"
    directory.mkdir(parents=True)
    wavelength = np.linspace(430.0, 440.0, 11)
    rng = np.random.default_rng(12)
    thickness = rng.uniform(30.0, 70.0, size=(samples, layers)).astype(np.float32)
    split = np.array([0] * 8 + [1] * 2 + [2] * 2, dtype=np.uint8)
    indices, labels = alternating_indices(wavelength, layers, model="dispersive")
    reflection, transmission, absorption = batch_coherent_normal_incidence(
        wavelength, thickness, indices
    )
    np.save(directory / "wavelength_nm.npy", wavelength)
    np.save(directory / "thickness_nm.npy", thickness)
    np.save(directory / "split.npy", split)
    np.save(directory / "R.npy", reflection.astype(np.float32))
    np.save(directory / "T.npy", transmission.astype(np.float32))
    np.save(directory / "A.npy", absorption.astype(np.float32))
    metadata = {
        "geometry": "air-(finite multilayer)-air",
        "incidence": "normal",
        "coherence": "coherent",
        "n_incident": 1.0,
        "n_substrate": 1.0,
        "layers": layers,
        "samples": samples,
        "wavelength_points": wavelength.size,
        "material_model": "dispersive",
        "thickness_source": "generated_independent_uniform",
        "layer_materials_from_incident_side": labels,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


class SurrogateLabelTests(unittest.TestCase):
    def test_prepared_labels_are_matched_and_last_layer_behavior_differs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = _write_dataset(Path(temporary))
            dataset = inspect_dataset(directory)
            manifest_path = prepare_dataset_labels(
                dataset,
                stages=GENERATED_STAGES,
                batch_size=5,
                overwrite=False,
            )
            self.assertTrue(manifest_path.is_file())
            legacy = np.load(
                directory / "surrogate_labels" / "stage0_legacy_amplitude.npy"
            )
            finite = np.load(
                directory
                / "surrogate_labels"
                / "stage3_finite_stack_legacy_indices.npy"
            )
            self.assertEqual(legacy.shape, (12, 11))
            self.assertEqual(finite.shape, (12, 11))
            for stage in GENERATED_STAGES:
                self.assertTrue(
                    (directory / "surrogate_labels" / f"{stage}.npy").is_file()
                )

            changed = np.load(directory / "thickness_nm.npy")
            changed[:, -1] += 1.0
            from legacy_model import batch_uploaded_matlab_normal_incidence

            legacy_changed = batch_uploaded_matlab_normal_incidence(
                np.load(directory / "wavelength_nm.npy"), changed
            ).amplitude
            np.testing.assert_array_equal(legacy, legacy_changed.astype(np.float32))
            wavelength = np.load(directory / "wavelength_nm.npy")
            legacy_indices, _ = alternating_indices(
                wavelength, dataset.layers, model="legacy_permittivity"
            )
            finite_changed = batch_coherent_normal_incidence(
                wavelength, changed, legacy_indices
            )[1]
            self.assertGreater(float(np.sqrt(np.mean((finite - finite_changed) ** 2))), 1e-6)

    def test_matrix_dry_run_does_not_require_torch(self) -> None:
        available = np.arange(100, dtype=np.int64)
        first = _fixed_subset(available, 20, subset_seed=77, split_code=0)
        second = _fixed_subset(available, 20, subset_seed=77, split_code=0)
        np.testing.assert_array_equal(first, second)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = _write_dataset(root)
            prepare_dataset_labels(
                inspect_dataset(directory),
                stages=("stage0_legacy_amplitude",),
                batch_size=6,
                overwrite=False,
            )
            args = parse_matrix_args(
                [
                    "--root",
                    str(root),
                    "--output",
                    str(root / "results"),
                    "--layers",
                    "4",
                    "--labels",
                    "stage0_legacy_amplitude",
                    "stage5_corrected_dispersive_power",
                    "--seeds",
                    "1",
                    "--devices",
                    "0",
                    "1",
                    "--dry-run",
                ]
            )
            failed_job = (
                root
                / "results"
                / "N04_s0_legacy_amplitude_seed01"
            )
            failed_job.mkdir(parents=True)
            (failed_job / "training.log").write_text(
                "v1.2.0 launcher-created log", encoding="utf-8"
            )
            manifest = run_matrix(args)
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["job_count"], 2)
            self.assertTrue(all(job["status"] == "planned" for job in payload["jobs"]))
            legacy_job = next(
                job for job in payload["jobs"] if job["label"] == "stage0_legacy_amplitude"
            )
            self.assertIn("--overwrite", legacy_job["command"])
            self.assertEqual(Path(legacy_job["log"]).parent.name, "_logs")
            self.assertNotEqual(Path(legacy_job["log"]).parent, failed_job)


class ErrorIdentityTests(unittest.TestCase):
    def test_integrated_response_uses_current_numpy_api(self) -> None:
        wavelength = np.array([430.0, 500.0, 700.0])
        spectra = np.array([[0.0, 1.0, 2.0], [0.4, 0.4, 0.4]])
        result = _integrated_response(spectra, wavelength)
        expected_first = (
            0.5 * (1.0 + 0.0) * (500.0 - 430.0)
            + 0.5 * (2.0 + 1.0) * (700.0 - 500.0)
        ) / (700.0 - 430.0)
        np.testing.assert_allclose(result, [expected_first, 0.4], atol=1e-15)

    def test_mse_decomposition_closes_with_signed_cross_term(self) -> None:
        prediction = np.array([[0.3, 0.8], [0.5, 0.2]])
        label = np.array([[0.2, 0.7], [0.4, 0.4]])
        corrected = np.array([[0.1, 0.9], [0.6, 0.3]])
        terms = mse_decomposition(prediction, label, corrected)
        self.assertAlmostEqual(terms["closure_residual"], 0.0, places=15)
        self.assertAlmostEqual(
            terms["total_corrected_mse"],
            terms["surrogate_mse"]
            + terms["label_definition_mse"]
            + terms["cross_term"],
            places=15,
        )

    def test_aggregate_requires_and_summarizes_complete_replicates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results"
            for label_index, label in enumerate(
                ("stage0_legacy_amplitude", "stage5_corrected_dispersive_power")
            ):
                for seed in (1, 2):
                    job = results / f"{label}_{seed}"
                    job.mkdir(parents=True)
                    surrogate_mse = 0.01 + 0.001 * seed
                    label_mse = 0.04 if label_index == 0 else 0.0
                    cross_term = 0.002 if label_index == 0 else 0.0
                    total_mse = surrogate_mse + label_mse + cross_term
                    metrics = {
                        "status": "complete",
                        "layers": 8,
                        "label": label,
                        "seed": seed,
                        "test_rmse_vs_training_label": surrogate_mse**0.5,
                        "test_rmse_vs_corrected_target": total_mse**0.5,
                        "label_definition_rmse_vs_corrected_target": label_mse**0.5,
                        "mse_decomposition": {
                            "surrogate_mse": surrogate_mse,
                            "label_definition_mse": label_mse,
                            "cross_term": cross_term,
                            "total_corrected_mse": total_mse,
                            "closure_residual": 0.0,
                        },
                        "integrated_transmission_rmse_vs_corrected_target": 0.01,
                        "last_layer_sensitivity": {
                            "model_predicted_change_rmse": 0.0 if label_index == 0 else 0.008,
                            "training_physics_true_change_rmse": 0.0 if label_index == 0 else 0.009,
                            "corrected_physics_true_change_rmse": 0.009,
                        },
                        "last_layer_permutation_importance": {
                            "delta_mse_vs_training_label": 0.0 if label_index == 0 else 0.001,
                        },
                        "best_epoch": 12,
                        "controlled_protocol_sha256": "protocol-n08",
                        "source_hashes": {
                            "thickness_nm.npy": "design-n08",
                            "split.npy": "split-n08",
                            "corrected_target_T.npy": "corrected-n08",
                            "selected_split_index_content": "selected-n08",
                        },
                    }
                    (job / "metrics.json").write_text(
                        json.dumps(metrics), encoding="utf-8"
                    )
            output = root / "analysis"
            args = parse_aggregate_args(
                [
                    "--root",
                    str(results),
                    "--output",
                    str(output),
                    "--expected-layers",
                    "8",
                    "--expected-labels",
                    "stage0_legacy_amplitude",
                    "stage5_corrected_dispersive_power",
                    "--expected-seeds",
                    "1",
                    "2",
                    "--archive",
                ]
            )
            manifest = aggregate(args)
            self.assertTrue(manifest.is_file())
            self.assertTrue((output / "surrogate_summary.csv").is_file())
            self.assertTrue((output / "paired_physics_label_comparison.csv").is_file())
            self.assertTrue((output / "surrogate_vs_physics_error.png").is_file())
            self.assertTrue((output / "learned_final_layer_sensitivity.pdf").is_file())
            self.assertTrue((root / "analysis.zip").is_file())


if __name__ == "__main__":
    unittest.main()
