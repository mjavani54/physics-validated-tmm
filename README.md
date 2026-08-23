# Physics-Validated TMM for SiO2/TiO2 Multilayers

Reproducible Python tools for coherent, normal-incidence transfer-matrix
calculations in finite alternating SiO2/TiO2 multilayers:

> air – finite multilayer – air

The repository generates random thickness designs, computes power reflection
`R`, transmission `T`, and absorption `A`, exports analysis-ready NumPy and CSV
files, and quantifies the errors introduced by the legacy thesis model.

This is an **analytically validated and independently cross-checked TMM
implementation**. It is not Lumerical-, FDTD-, FEM-, or experimentally
validated.

## Paper-supporting release

Version 1.3.0 includes the final compact results from the seven-layer-count
physics decomposition and the controlled 70-job neural-surrogate matrix. The
repository tracks aggregate CSV/JSON tables and publication figures, but not
the multi-gigabyte raw spectral arrays or neural-network checkpoints.

The final audit found all 70 surrogate jobs complete, no log warnings or
tracebacks, and a maximum absolute exact-MSE closure residual of `2.776e-17`.
Every one of the 35 paired seed-by-layer comparisons favored the models trained
on corrected power labels. These are results within the stated TMM model; they
do not add independent full-wave or experimental validation.

To verify the release and regenerate all nine figure sets from the tracked
tables:

```bash
python -m pip install -e ".[paper]"
python analysis/verify_release.py
python analysis/reproduce_paper_figures.py
```

See [`docs/PAPER_REPRODUCIBILITY.md`](docs/PAPER_REPRODUCIBILITY.md) for the
from-scratch workflow and [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md)
for the raw-data archival policy.

## Main capabilities

- seeded random multilayer generation within user-specified thickness bounds;
- memory-batched calculation for large datasets;
- automatic output naming from layer count, sample count, and thickness bounds;
- chunked CSV export that does not load a full response matrix into memory;
- analytic tests and comparison with an independent Fresnel recursion;
- energy-conservation and finite-value quality control;
- controlled decomposition of five errors in the uploaded legacy MATLAB model;
- matched legacy/corrected surrogate training with an exact MSE error identity;
- layerwise permutation importance and direct final-layer sensitivity tests;
- replicate-aware four-GPU orchestration and result aggregation;
- final audited aggregate results and publication figures;
- portable release verification and figure regeneration;
- optional paired analysis using an existing thickness matrix.

## Physics scope

The strict built-in benchmark uses 430–700 nm at 1 nm spacing. The 430 nm
lower limit is enforced because the selected DeVore ordinary-ray rutile model
was reported over 0.43–1.53 micrometres. The code refuses to extrapolate that
model. A 400–700 nm calculation requires a measured TiO2 table with columns
`wavelength_nm,n,k` that covers the full interval.

The corrected solver:

1. reports power coefficients rather than `abs(t)` field amplitude;
2. applies the incident/exit optical-flux factor to transmittance;
3. treats every specified thickness as a finite layer and includes the final
   layer/air interface;
4. interprets 1.46 as the legacy silica refractive index, not a permittivity;
5. uses wavelength-dependent Malitson SiO2 and DeVore rutile TiO2 models.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Installation provides eight commands:

- `run-tmm-study`
- `generate-tmm-dataset`
- `tmm-error-decomposition`
- `analyze-tmm-study`
- `prepare-surrogate-labels`
- `train-tmm-surrogate`
- `run-surrogate-matrix`
- `aggregate-surrogate-results`

The original script commands, such as `python run_tmm_study.py`, also remain
available.

## Validate the implementation

```bash
python -m unittest discover -s tests -v
```

The 25-test suite covers analytic interfaces, an antireflection layer,
lossless energy conservation, agreement with an independent Fresnel recursion,
batch/scalar equivalence, passive absorption, material-model range guards,
legacy last-layer inertia, design-file handling, and CSV round-trip integrity.

## Matched neural-surrogate experiment

Version 1.3.0 provides the matched-surrogate research stage: train otherwise
identical neural networks on the original legacy amplitude labels and corrected
dispersive power labels, then evaluate both against corrected TMM physics. The
design arrays and original train/validation/test memberships are preserved.
Every primary job is
capped at 40,000/5,000/5,000 train/validation/test structures so the 200,000-
sample N=20 dataset does not receive four times as much data as the 50,000-
sample datasets. A fixed subset seed is independent of the model-training seed.

Prepare the primary legacy labels across the seven completed datasets:

```bash
prepare-surrogate-labels \
  --root /path/to/all/datasets \
  --expected-layers 8 10 12 14 16 18 20 \
  --stages stage0_legacy_amplitude
```

Use the official PyTorch selector at
<https://pytorch.org/get-started/locally/> to install the CUDA build compatible
with the machine. Then dry-run the controlled three-layer, three-seed pilot:

```bash
run-surrogate-matrix \
  --root /path/to/all/datasets \
  --output surrogate_pilot_results \
  --layers 8 14 20 \
  --labels stage0_legacy_amplitude stage5_corrected_dispersive_power \
  --seeds 1 2 3 \
  --devices 0 1 2 3 \
  --max-train-samples 40000 \
  --max-validation-samples 5000 \
  --max-test-samples 5000 \
  --dry-run
```

Remove `--dry-run` only after inspecting the 18 planned jobs. Aggregate a
completed pilot with:

```bash
aggregate-surrogate-results \
  --root surrogate_pilot_results \
  --output surrogate_pilot_analysis \
  --expected-layers 8 14 20 \
  --expected-labels stage0_legacy_amplitude stage5_corrected_dispersive_power \
  --expected-seeds 1 2 3 \
  --archive
```

The per-job analysis retains the signed cross term in

```text
MSE(prediction - corrected) = MSE(prediction - label)
                            + MSE(label - corrected)
                            + 2 mean[(prediction-label)(label-corrected)].
```

It also checks whether the trained network learns the legacy model's inert
final thickness or the corrected finite stack's nonzero final-layer response.
The complete experimental rationale, acceptance gates, mechanistic labels, and
full 70-job command are in [`docs/SURROGATE_STUDY.md`](docs/SURROGATE_STUDY.md).

## Analyze all layer counts without transferring the large datasets

Place all completed `corrected_random_*` folders below one parent directory and
run:

```bash
analyze-tmm-study \
  --root /path/to/parent/directory \
  --expected-layers 8 10 12 14 16 18 20 \
  --output multilayer_analysis \
  --archive
```

The script recursively discovers completed runs and reads only:

- `metadata.json`;
- `workflow_summary.json`;
- `decomposition/error_decomposition_summary.json`;
- `decomposition/error_decomposition_per_sample.csv`.

It does not load `R.npy`, `T.npy`, `A.npy`, or the large spectral CSV files.
Before combining results, it requires matching geometry, wavelength grid,
material model, incident/exit media, design source, and other physics settings.
It also verifies every requested layer count and rejects duplicate runs.

The output contains:

- `dataset_audit.csv`;
- `cross_layer_metric_summary.csv` with distribution statistics and 95% block-
  bootstrap confidence intervals;
- `cross_layer_trends.csv` with descriptive slopes and correlations;
- `paper_tables.md`;
- three figures in both 300-dpi PNG and vector PDF formats;
- `cross_layer_analysis_summary.json` and `analysis_manifest.json`;
- `multilayer_analysis.zip`, when `--archive` is supplied.

Upload only that compact results ZIP for the next manuscript stage.

Do not casually mix even and odd layer counts. With an alternating stack that
starts with SiO2, even and odd N terminate in different materials. A 19-layer
case among otherwise even layer counts therefore confounds layer-count scaling
with exit-side material. The analyzer rejects mixed parity by default. The
`--allow-mixed-parity` option exists only for a deliberately stratified study;
it should not be used to bypass a possible typo.

## Run a random-design study

The five study inputs requested for the paper are:

```bash
run-tmm-study \
  --layers 20 \
  --samples 200000 \
  --min-thickness 30 \
  --max-thickness 70 \
  --decomposition-samples 50000
```

No design file is read in this mode. Every layer thickness is sampled
independently from a uniform distribution on the specified interval. The
default seed is `20260820`; use `--seed` to change it.

If `--output` is omitted, the example is written to:

```text
corrected_random_N20_200000samples_d30to70nm
```

The decomposition sample count is recorded in `workflow_summary.json`; it is
not part of the directory name. Existing nonempty output directories are
protected unless `--overwrite` is explicitly supplied.

## Generated files

| File | Shape or role |
| --- | --- |
| `thickness_nm.npy` | `(samples, layers)` design matrix |
| `R.npy`, `T.npy`, `A.npy` | `(samples, wavelengths)` power responses |
| `wavelength_nm.npy` | explicit wavelength grid |
| `split.npy` | 0=train, 1=validation, 2=test |
| `design_parameters_nm.csv` | CSV version of the design matrix |
| `reflection.csv` | CSV version of `R.npy` |
| `transmission.csv` | CSV version of `T.npy` |
| `wavelength_nm.csv` | response-column wavelength mapping |
| `split.csv` | CSV version of the split assignments |
| `metadata.json` | geometry, material models, seed, units, and hashes |
| `workflow_summary.json` | quality-control and workflow summary |
| `decomposition/error_decomposition_summary.json` | aggregate error statistics |
| `decomposition/error_decomposition_per_sample.csv` | sample-level error metrics |

CSV matrices are numeric and headerless, with samples in rows. The `.npy`
files are the authoritative analysis format because they are smaller, faster,
and preserve the stored dtype. For 200,000 samples and 271 wavelengths, each
response contains 54.2 million values; the reflection and transmission CSVs
can exceed 1 GB together and should not be opened in Excel.

## Error-decomposition definition

The decomposition reports per-spectrum RMSE for this cumulative correction
chain:

1. legacy field amplitude to squared amplitude;
2. squared amplitude to exit-flux-normalized power;
3. semi-infinite final material to a finite final layer with an air exit;
4. legacy silica interpretation to the corrected constant silica index;
5. constant indices to wavelength-dependent indices.

It also perturbs the last layer by 1 nm. The legacy response is exactly
unchanged because that thickness is mathematically unused; the corrected
finite-stack response generally changes.

## Optional paired mode

To evaluate the original structures rather than independent random structures:

```bash
run-tmm-study \
  --layers 8 \
  --samples 50000 \
  --min-thickness 30 \
  --max-thickness 70 \
  --decomposition-samples 50000 \
  --designs SiO2_TiO2_8_layer_50K_200_points_DS.csv
```

Legacy thesis CSVs store samples in columns, which is the default input
orientation. Paired runs preserve selected source-column identifiers in
`source_sample_index.npy`.

Random and paired studies answer different questions. Random designs provide
an independent benchmark; they cannot support claims specifically about the
original thesis structures. Use paired designs when making a direct claim
about changes to the published dataset.

## Repository structure

```text
.
├── run_tmm_study.py          # complete study workflow
├── generate_dataset.py       # dataset generator
├── validated_tmm.py          # corrected TMM and independent cross-check
├── materials.py              # optical-property models
├── legacy_model.py           # legacy MATLAB-model emulator
├── error_decomposition.py    # controlled error analysis
├── analyze_multilayer_study.py # cross-layer synthesis and figures
├── prepare_surrogate_labels.py # matched legacy/correction-stage labels
├── train_surrogate.py          # controlled PyTorch training and diagnostics
├── run_surrogate_matrix.py     # multi-GPU layer/label/seed orchestration
├── aggregate_surrogate_results.py # replicate tables and figures
├── csv_export.py             # chunked CSV writer
├── analysis/                 # final audit, release check, figure recreation
├── results/                  # compact audited paper tables and figures
├── tests/                    # numerical and workflow tests
├── docs/                     # physics and output documentation
└── .github/workflows/        # continuous integration
```

## Scientific limitations

- coherent, isotropic, nonmagnetic layers at normal incidence only;
- no angular or polarization dependence away from normal incidence;
- no surface roughness, thickness disorder, partial coherence, or interface
  mixing unless explicitly added by the user;
- the DeVore model describes bulk crystalline rutile and may not represent an
  amorphous or polycrystalline deposited TiO2 film;
- no claim of FDTD, FEM, Lumerical, or experimental agreement is justified by
  this repository alone.

The final point matters. Energy conservation and agreement between two TMM
formulations validate the mathematics and implementation; they do not validate
the assumed optical constants for a fabricated sample.

## Material references

- I. H. Malitson, *Journal of the Optical Society of America* **55**,
  1205–1209 (1965), DOI: `10.1364/JOSA.55.001205`.
- J. R. DeVore, *Journal of the Optical Society of America* **41**,
  416–419 (1951), DOI: `10.1364/JOSA.41.000416`.

## Citation and license

If this software contributes to a publication, cite the archived software
release and the associated paper when available. `CITATION.cff` provides the
software citation metadata.

Released under the MIT License. See `LICENSE`.
