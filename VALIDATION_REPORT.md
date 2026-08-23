# Validation report

Validation date: 2026-08-23  
Release: 1.3.0

## Local release checks

The following commands completed successfully in the release workspace:

```bash
python -m unittest discover -s tests -v
python analysis/verify_release.py
python analysis/reproduce_paper_figures.py --formats png --dpi 100
python -m pip wheel . --no-deps
```

The unit suite passed **25/25 tests**. The result verifier confirmed package and
citation versions, every physics-manifest hash and size, the repository-level
result checksums, the final surrogate audit, and the absence of tracked
machine-specific paths. Figure regeneration produced all nine expected PNG
files. A wheel was built as `physics_validated_tmm-1.3.0-py3-none-any.whl`; its
metadata contained all eight console entry points.

A 12-structure, four-layer command-line smoke study also completed with a
31–69 nm design interval and five decomposition structures. It produced design,
reflection, transmission, wavelength, and split CSV exports. The response shape
was `(12, 271)`, all stored values were finite, and the maximum float32
energy-balance residual was `2.980e-08`.

GitHub Actions is configured to repeat the 25 tests on Python 3.10–3.13 and to
verify the tracked paper results and regenerate figures on Python 3.12. A local
test does not imply that the remote workflow has already run; its status should
be checked after upload.

## Solver coverage

The tests cover:

- empty air–air and bare Fresnel interfaces;
- a quarter-wave antireflection layer;
- agreement between characteristic matrices and an independent Fresnel
  recursion;
- lossless energy conservation and passive-film absorption;
- batch/scalar and legacy vectorized/scalar agreement;
- Malitson reference values and the DeVore wavelength-range guard;
- the legacy inert final thickness and corrected finite-stack sensitivity;
- source-design orientation, unit conversion, seeding, and layer-count checks;
- chunked CSV round trips and SHA-256 manifest entries;
- cross-layer discovery, comparability checks, bootstrap outputs, and parity
  rejection;
- matched surrogate labels, exact signed-cross-term MSE closure, matrix dry
  runs, NumPy integration compatibility, and replicate aggregation;
- release result manifests, audit invariants, metadata, and private-path checks.

## Final physics-decomposition audit

The compact physics results contain even layer counts N = 8, 10, 12, 14, 16,
18, and 20. N = 8–18 use 50,000 generated and 50,000 decomposition structures;
N = 20 uses 200,000 generated and 50,000 decomposition structures. All datasets
share the air–finite-multilayer–air geometry, 430–700 nm grid, dispersive
material model, 30–70 nm independent uniform thickness sampling, and seed
`20260820`.

The analysis manifest verifies three tables, two JSON/Markdown files, and three
figures in PNG and PDF. Its documented warning is methodological rather than a
failure: structures at different layer counts are not paired observations.

## Final surrogate-matrix audit

The supplied final analysis reports:

- 70/70 parsed and complete jobs;
- no logged warnings, tracebacks, or audit issues;
- maximum absolute exact-MSE closure residual of `2.776e-17`;
- 39/70 jobs satisfying the practical plateau criterion;
- identical target, design, split, selected-index, software, GPU, and
  controlled-protocol provenance within each layer count;
- all 35 paired seed-by-layer comparisons favoring corrected power labels;
- corrected-physics error reduction ranging from 85.87% to 97.75% across layer
  counts.

The GPU training itself was not repeated in this packaging environment. The
release validation audits the supplied 70-job outputs, provenance, identities,
and compact tables; it does not claim an independent second training run.

## Interpretation boundary

These checks validate the mathematics, implementation, internal provenance,
and consequences of the compared label definitions under the documented TMM
assumptions. They do not provide Lumerical, FDTD, FEM, fabrication, or
experimental validation. The selected bulk material models may not represent a
particular deposited TiO2/SiO2 stack without independent optical-constant or
device measurements.
