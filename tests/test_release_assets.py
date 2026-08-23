import hashlib
import json
import re
import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


class ReleaseAssetTests(unittest.TestCase):
    def test_physics_result_manifest(self):
        result_root = ROOT / "results" / "physics_decomposition"
        manifest = json.loads(
            (result_root / "analysis_manifest.json").read_text(encoding="utf-8")
        )
        for relative, expected in manifest.items():
            with self.subTest(relative=relative):
                path = result_root / relative
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_size, expected["size_bytes"])
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    expected["sha256"],
                )

    def test_surrogate_result_audit(self):
        path = ROOT / "results" / "surrogate_study" / "final_analysis_report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        audit = report["audit"]
        self.assertEqual(audit["expected_jobs"], 70)
        self.assertEqual(audit["parsed_jobs"], 70)
        self.assertEqual(audit["manifest_complete_jobs"], 70)
        self.assertEqual(audit["audit_issues"], [])
        self.assertEqual(audit["log_findings"], [])
        self.assertLessEqual(audit["max_abs_mse_closure_residual"], 1e-12)
        self.assertTrue(
            report["headline"][
                "all_35_seed_layer_pairs_favor_corrected_labels"
            ]
        )

    def test_release_versions_and_private_paths(self):
        with (ROOT / "pyproject.toml").open("rb") as handle:
            version = tomllib.load(handle)["project"]["version"]
        self.assertEqual(version, "1.3.0")

        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertRegex(citation, r"(?m)^version:\s*1\.3\.0$")

        forbidden = re.compile(
            re.escape("/mnt/c/" + "Users/")
            + "|"
            + re.escape("/workspace/" + "scratch/")
            + "|"
            + re.escape("C:\\" + "Users\\")
        )
        suffixes = {".csv", ".json", ".md", ".py", ".toml", ".yml", ".yaml"}
        for path in ROOT.rglob("*"):
            if path.is_file() and path.suffix.lower() in suffixes:
                with self.subTest(path=path.relative_to(ROOT)):
                    text = path.read_text(encoding="utf-8", errors="replace")
                    self.assertIsNone(forbidden.search(text))


if __name__ == "__main__":
    unittest.main()
