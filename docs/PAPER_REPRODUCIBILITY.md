# Paper reproducibility guide

This repository supports the manuscript study of physics-definition errors in
multilayer transfer-matrix data and their propagation into neural surrogates.
The tracked tables and figures are the final audited outputs; the large raw
spectral arrays and neural-network checkpoints are not stored in Git.

## Study configuration

The physics datasets use coherent, normal-incidence, finite
air–multilayer–air stacks with alternating SiO2/TiO2 layers. Thicknesses were
sampled independently and uniformly from 30 to 70 nm with seed `20260820`.
The wavelength grid is 430–700 nm in 1 nm increments. The 430 nm lower bound
keeps the DeVore rutile model within its reported range.

| Layers | Generated structures | Decomposition structures |
| ---: | ---: | ---: |
| 8, 10, 12, 14, 16, 18 | 50,000 each | 50,000 each |
| 20 | 200,000 | 50,000 |

The surrogate matrix contains 70 jobs: seven layer counts, two label
definitions, and five training seeds. Each job uses 40,000/5,000/5,000 fixed
train/validation/test examples, five hidden layers of width 400, a 400-epoch
cap, and deterministic execution. The design, split, selected-index, target,
and controlled-protocol hashes were checked within each layer count.

## Recreate figures from the tracked tables

This is the fastest reproducibility check and does not require PyTorch, the raw
datasets, or a GPU:

```bash
python -m pip install -e .
python analysis/verify_release.py
python analysis/reproduce_paper_figures.py \
  --results-root results \
  --output reproduced_paper_figures
```

The script writes nine figure sets in PNG and PDF. They are regenerated from
the tracked aggregate CSV files. The publication originals are retained under
`results/`; minor rendering differences can occur across Matplotlib versions.

| Figure family | Source table |
| --- | --- |
| Cross-layer surrogate performance | `results/surrogate_study/cross_layer_summary.csv` |
| Exact MSE decomposition | `results/surrogate_study/error_decomposition_summary.csv` |
| Final-layer sensitivity | `results/surrogate_study/last_layer_sensitivity_summary.csv` |
| Spectral error heatmaps | `results/surrogate_study/spectral_rmse_summary.csv` |
| Convergence audit | `results/surrogate_study/convergence_summary.csv` |
| Permutation importance | `results/surrogate_study/permutation_importance_summary.csv` |
| Physics corrections and direct perturbation | `results/physics_decomposition/cross_layer_metric_summary.csv` |

## Regenerate the physics datasets and decomposition

For N = 8–18, run the following command with the appropriate even layer
count:

```bash
python run_tmm_study.py \
  --layers 8 \
  --samples 50000 \
  --min-thickness 30 \
  --max-thickness 70 \
  --decomposition-samples 50000 \
  --seed 20260820
```

For N = 20, change `--samples` to `200000` while retaining 50,000
decomposition structures. After all seven runs complete:

```bash
python analyze_multilayer_study.py \
  --root /path/to/all/datasets \
  --expected-layers 8 10 12 14 16 18 20 \
  --output multilayer_analysis \
  --archive
```

## Re-run the 70-job surrogate matrix

Prepare legacy labels, inspect the matrix with `--dry-run`, and only then start
GPU training:

```bash
python prepare_surrogate_labels.py \
  --root /path/to/all/datasets \
  --expected-layers 8 10 12 14 16 18 20 \
  --stages stage0_legacy_amplitude

python run_surrogate_matrix.py \
  --root /path/to/all/datasets \
  --output surrogate_full_results \
  --layers 8 10 12 14 16 18 20 \
  --labels stage0_legacy_amplitude stage5_corrected_dispersive_power \
  --seeds 1 2 3 4 5 \
  --devices 0 1 2 3 \
  --hidden-layers 5 \
  --hidden-width 400 \
  --epochs 400 \
  --max-train-samples 40000 \
  --max-validation-samples 5000 \
  --max-test-samples 5000 \
  --dry-run
```

Remove `--dry-run` after checking all planned commands. The exact devices and
CUDA installation are machine dependent; use the official PyTorch selector
for the installed driver.

The strict final audit accepts paths through environment variables:

```bash
TMM_SURROGATE_INPUT_ROOT=/path/to/surrogate_full_results \
TMM_SURROGATE_ANALYSIS_OUTPUT=paper_analysis_output \
python analysis/analyze_final_surrogate_matrix.py
```

Optionally set `TMM_SURROGATE_INPUT_ARCHIVE` to record the source archive name
and SHA-256 in the audit report.

## Scope of the validation

The implementation is checked against analytic interfaces, energy
conservation, an antireflection layer, and an independent Fresnel recursion.
Those checks validate the TMM formulation and implementation under the stated
assumptions. They do not constitute Lumerical, FDTD, FEM, or experimental
validation, and they do not establish that the selected bulk optical constants
represent a particular deposited film.
