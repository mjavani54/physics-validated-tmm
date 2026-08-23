# Changelog

All notable changes to this project are documented here.

## 1.3.0 — 2026-08-23

- Added the final compact seven-layer-count physics-decomposition results and
  the audited 70-job matched-surrogate results used for manuscript preparation.
- Added publication PNG/PDF figures and aggregate CSV/JSON tables while keeping
  large spectral arrays and neural-network checkpoints outside Git.
- Added a portable strict surrogate-audit script and a lightweight script that
  regenerates nine paper figure sets from the tracked result tables.
- Added release verification for result manifests, exact MSE closure, metadata,
  and accidental machine-specific paths.
- Added paper reproducibility, data-availability, release-checklist, and release-
  notes documents.
- Extended continuous integration with compact-result verification and a figure-
  generation smoke test; the local suite now contains 25 tests.

## 1.2.2 — 2026-08-22

- Replaced the removed NumPy `np.trapz` API with a compatibility helper that
  uses `np.trapezoid` on current NumPy and retains a NumPy 1.24 fallback.
- Moved checkpoint, selected-index, and training-history writes immediately
  after fitting so later diagnostic failures cannot discard trained weights.
- Added a numerical regression test for wavelength-integrated responses,
  bringing the suite to 22 tests.

## 1.2.1 — 2026-08-22

- Fixed a matrix-runner defect that created `training.log` inside a job output
  directory before launching `train_surrogate.py`, causing every job to fail
  the nonempty-directory protection check.
- Moved launcher logs to `surrogate_pilot_results/_logs/` and made incomplete
  isolated job directories automatically resumable.
- Added a regression check for resuming the failed v1.2.0 directory layout.

## 1.2.0 — 2026-08-22

- Added matched-label generation for all five correction stages while reusing
  the existing corrected dispersive target.
- Added controlled PyTorch surrogate training with shared designs, splits,
  architecture, optimization settings, and seed handling.
- Added an exact prediction-versus-corrected-physics MSE decomposition that
  retains the signed surrogate/label cross term.
- Added wavelength-resolved errors, integrated-transmission errors, layerwise
  permutation importance, and a +1 nm final-layer sensitivity experiment.
- Added a four-GPU matrix runner with dry-run manifests and replicate-aware
  result aggregation, figures, and compact archives.
- Added five numerical/workflow tests, bringing the suite to 21 tests.

## 1.1.0 — 2026-08-22

- Added automatic discovery and strict comparability auditing across multiple
  completed multilayer datasets.
- Added a guard against mixing even and odd layer counts, which changes the
  exit-side material in an alternating stack and confounds layer-count trends.
- Added block-bootstrap confidence intervals, cross-layer descriptive trends,
  paper-ready tables, and publication figures.
- Added a compact results archive option so large spectral datasets do not need
  to be transferred.
- Added three synthetic cross-layer workflow tests, bringing the suite to 16
  tests.

## 1.0.0 — 2026-08-22

- Added a corrected characteristic-matrix solver for finite air–multilayer–air
  stacks.
- Added an independent lossless Fresnel-recursion cross-check.
- Added cited Malitson SiO2 and DeVore rutile TiO2 dispersion models with range
  enforcement.
- Added seeded, memory-batched random-design generation.
- Added automatic output naming from layers, samples, and thickness bounds.
- Added chunked design, reflection, transmission, wavelength, and split CSV
  export.
- Added legacy-model emulation and five-stage error decomposition.
- Added 13 analytic, numerical, workflow, and CSV-integrity tests.
- Added installable command-line entry points and GitHub Actions CI.
