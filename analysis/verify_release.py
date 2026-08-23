#!/usr/bin/env python3
"""Verify the tracked paper results and release metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VERSION = "1.3.0"
EXPECTED_PHYSICS_LAYERS = [8, 10, 12, 14, 16, 18, 20]


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_physics_manifest(root: Path, errors: list[str]) -> None:
    result_root = root / "results" / "physics_decomposition"
    manifest_path = result_root / "analysis_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        path = result_root / relative
        if not path.is_file():
            errors.append(f"Missing physics result: {path.relative_to(root)}")
            continue
        if path.stat().st_size != int(expected["size_bytes"]):
            errors.append(f"Size mismatch: {path.relative_to(root)}")
        if digest(path) != expected["sha256"]:
            errors.append(f"SHA-256 mismatch: {path.relative_to(root)}")

    summary = json.loads(
        (result_root / "cross_layer_analysis_summary.json").read_text(
            encoding="utf-8"
        )
    )
    if summary["layer_counts"] != EXPECTED_PHYSICS_LAYERS:
        errors.append("Unexpected layer counts in physics summary")


def verify_surrogate_report(root: Path, errors: list[str]) -> None:
    result_root = root / "results" / "surrogate_study"
    report = json.loads(
        (result_root / "final_analysis_report.json").read_text(encoding="utf-8")
    )
    audit = report["audit"]
    if audit["expected_jobs"] != 70 or audit["parsed_jobs"] != 70:
        errors.append("Surrogate report does not contain the complete 70-job matrix")
    if audit["manifest_complete_jobs"] != 70:
        errors.append("Surrogate manifest does not report 70 complete jobs")
    if audit["log_findings"] or audit["audit_issues"]:
        errors.append("Surrogate report contains audit or log findings")
    if audit["max_abs_mse_closure_residual"] > 1e-12:
        errors.append("Surrogate MSE decomposition closure exceeds 1e-12")
    if not report["headline"]["all_35_seed_layer_pairs_favor_corrected_labels"]:
        errors.append("Not all paired comparisons favor corrected labels")

    required = {
        "cross_layer_summary.csv",
        "error_decomposition_summary.csv",
        "job_level_metrics.csv",
        "last_layer_sensitivity_summary.csv",
        "spectral_rmse_summary.csv",
    }
    missing = sorted(name for name in required if not (result_root / name).is_file())
    if missing:
        errors.append(f"Missing surrogate tables: {', '.join(missing)}")


def verify_result_checksums(root: Path, errors: list[str]) -> None:
    checksum_path = root / "results" / "CHECKSUMS.sha256"
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = root / relative
        if not path.is_file():
            errors.append(f"Missing checksummed result: {relative}")
        elif digest(path) != expected:
            errors.append(f"Result checksum mismatch: {relative}")


def verify_metadata(root: Path, errors: list[str]) -> None:
    with (root / "pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    if version != EXPECTED_VERSION:
        errors.append(f"pyproject.toml version is {version}, expected {EXPECTED_VERSION}")

    citation = (root / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*[\"']?([^\"'\s]+)", citation, re.MULTILINE)
    if match is None or match.group(1) != EXPECTED_VERSION:
        found = match.group(1) if match else "missing"
        errors.append(f"CITATION.cff version is {found}, expected {EXPECTED_VERSION}")


def verify_no_private_paths(root: Path, errors: list[str]) -> None:
    text_suffixes = {".csv", ".json", ".md", ".py", ".toml", ".yml", ".yaml"}
    patterns = [
        "/mnt/c/" + "Users/",
        "/workspace/" + "scratch/",
        "C:\\" + "Users\\",
    ]
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(pattern in text for pattern in patterns):
            errors.append(f"Machine-specific path found in {path.relative_to(root)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPOSITORY_ROOT)
    return parser.parse_args()


def main() -> None:
    root = parse_args().root.resolve()
    errors: list[str] = []
    verify_physics_manifest(root, errors)
    verify_surrogate_report(root, errors)
    verify_result_checksums(root, errors)
    verify_metadata(root, errors)
    verify_no_private_paths(root, errors)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print("Release verification passed: metadata, manifests, audit, and paths are valid.")


if __name__ == "__main__":
    main()
