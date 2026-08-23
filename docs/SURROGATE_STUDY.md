# Matched surrogate-learning study

## Scientific question

The primary experiment asks whether a neural network can fit an internally
consistent but physically incorrect transmission label while still making
incorrect predictions relative to the corrected finite-stack power response.
The comparison is controlled: the design vectors, split membership, fixed
selected indices, architecture, optimizer settings, and training seeds are
identical. Only the label definition changes.

The available datasets are not all the same size: N = 8–18 contain 50,000
designs, whereas N = 20 contains 200,000. By default, every training job is
capped at 40,000 training, 5,000 validation, and 5,000 test structures. The
larger N = 20 split is subsampled with `--subset-seed 20260822`, independently
of the neural-network training seed. This prevents a fourfold N = 20 data
advantage from being mistaken for a layer-count effect.

The primary labels are:

- `stage0_legacy_amplitude`: the uploaded MATLAB `abs(t)` response, including
  its unused final thickness and semi-infinite exit material;
- `stage5_corrected_dispersive_power`: the existing `T.npy`, calculated as
  finite air–multilayer–air power transmittance with dispersive indices.

Stages 1–4 are mechanistic follow-ups. They isolate squaring the amplitude,
exit-flux normalization, making the last layer finite, correcting the constant
silica index, and adding material dispersion. They should be trained only after
the primary pilot succeeds.

## Exact error identity

For a model trained on label `y_label` and evaluated against corrected physics
`y_corrected`, define

```text
e_surrogate = prediction - y_label
e_label     = y_label - y_corrected
e_total     = prediction - y_corrected
```

Then

```text
MSE_total = MSE_surrogate + MSE_label
            + 2 mean(e_surrogate * e_label)
```

The signed cross term is essential. RMSE values cannot be added, and even the
two MSE terms do not generally add without the cross term. Every completed job
stores all four quantities and a numerical closure residual.

## Install the CUDA build

Use the official selector at <https://pytorch.org/get-started/locally/> for the
installed NVIDIA driver and CUDA environment. Then install this repository:

```bash
python -m pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

Do not assume that the CUDA toolkit version printed by `nvcc` determines the
correct wheel. The PyTorch selector and the NVIDIA driver compatibility are the
relevant checks.

## Prepare matched labels

The corrected target is already `T.npy`; it is not duplicated. For the primary
pilot, generate only the legacy-amplitude label:

```bash
python prepare_surrogate_labels.py \
  --root /path/to/all/datasets \
  --expected-layers 8 10 12 14 16 18 20 \
  --stages stage0_legacy_amplitude
```

Each label is written below its source dataset in `surrogate_labels/`. The
manifest hashes the design, split, corrected target, and generated label. The
command protects existing labels unless `--overwrite` is passed.

To prepare every mechanistic stage later:

```bash
python prepare_surrogate_labels.py \
  --root /path/to/all/datasets \
  --expected-layers 8 10 12 14 16 18 20 \
  --stages \
    stage0_legacy_amplitude \
    stage1_legacy_squared \
    stage2_legacy_flux_power \
    stage3_finite_stack_legacy_indices \
    stage4_corrected_constant_indices
```

## Primary pilot: N = 8, 14, and 20

First inspect the 18 commands without training:

```bash
python run_surrogate_matrix.py \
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

If the dataset paths, devices, labels, and output names are correct, rerun the
same command without `--dry-run`. One job runs per GPU at a time. Logs and
checkpoints are isolated by layer count, label, and seed. Completed jobs are
not repeated unless `--rerun-completed` is supplied.

Aggregate the pilot:

```bash
python aggregate_surrogate_results.py \
  --root surrogate_pilot_results \
  --output surrogate_pilot_analysis \
  --expected-layers 8 14 20 \
  --expected-labels stage0_legacy_amplitude stage5_corrected_dispersive_power \
  --expected-seeds 1 2 3 \
  --archive
```

## Pilot acceptance gates

Proceed to the full matrix only if all of the following hold:

1. all 18 jobs complete and the aggregate command finds no missing replicate;
2. provenance auditing confirms identical design, split, fixed-subset, target,
   and controlled-protocol hashes within every N;
3. every MSE closure residual is below the configured tolerance;
4. corrected-label models consistently achieve lower corrected-physics error
   than legacy-label models for every pilot N and seed;
5. the legacy model's learned final-layer change remains near its zero-valued
   training physics, while the corrected model resolves the nonzero corrected
   TMM change;
6. conclusions do not depend on one training seed, and learning curves do not
   show systematic non-convergence.

These are scientific gates, not post-hoc thresholds chosen to force a desired
result. If a gate fails, inspect learning curves, increase capacity or training
time identically for both labels, and repeat the pilot before expanding it.

## Full primary matrix

After the pilot passes, use all seven layer counts and five seeds:

```bash
python run_surrogate_matrix.py \
  --root /path/to/all/datasets \
  --output surrogate_full_results \
  --layers 8 10 12 14 16 18 20 \
  --labels stage0_legacy_amplitude stage5_corrected_dispersive_power \
  --seeds 1 2 3 4 5 \
  --devices 0 1 2 3
```

This is 70 jobs. The mechanistic stage chain is a separate secondary
experiment and should initially remain limited to N = 8, 14, and 20.

## Outputs per job

- `best_model.pt`: architecture, normalization, wavelength grid, and weights;
- `selected_split_indices.npz`: the fixed indices used for the controlled job;
- `metrics.json`: scalar errors, exact MSE terms, provenance hashes, device and
  software details;
- `training_history.csv`: normalized train/validation MSE by epoch;
- `per_wavelength_rmse.csv` and `test_error_arrays.npz`;
- `layer_permutation_importance.csv`;
- `surrogate_pilot_results/_logs/<job-name>.log` when launched by the matrix
  runner. Logs are deliberately outside job output directories so the
  nonempty-directory protection remains effective.

The final-layer perturbation uses a fixed +1 nm change and independently
calculates the true response for the training-label physics and corrected TMM
physics. This prevents permutation importance alone from being overinterpreted
as a physical sensitivity.

## Interpretation limits

This study validates consequences of label definitions within the stated TMM
assumptions. It does not add FDTD, FEM, Lumerical, fabrication, or experimental
validation. The material-model limits documented elsewhere in this repository
still apply.
