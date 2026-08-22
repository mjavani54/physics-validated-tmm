# Validation report

Validation date: 2026-08-22

## Solver checks

`python -m unittest discover -s tests -v` completed with **13/13 tests
passing**.  The suite covers:

- empty air–air stack;
- bare air–glass Fresnel interface;
- quarter-wave antireflection condition;
- agreement of characteristic matrices with an independent Fresnel recursion;
- lossless energy conservation;
- batch/scalar numerical agreement;
- positive absorptance for a passive lossy film;
- legacy inert-last-layer and corrected active-last-layer behavior;
- Malitson reference index and DeVore wavelength-range guard;
- legacy CSV orientation/unit conversion and seeded source-sample selection;
- rejection of a source design file whose layer count does not match the run;
- chunked CSV export, samples-as-rows orientation, numerical round-trip, and
  SHA-256 manifest entries.

The one-command runner was also exercised in both supported modes:

- random mode: 20 samples, four layers;
- paired mode: 20 seeded samples selected from a legacy-style eight-by-40 CSV
  stored in metres with samples in columns.

Both workflows completed generation, shape/finite-value checks, split creation,
energy checks, and error decomposition.  The paired output preserved the source
column identifiers in `source_sample_index.npy`.

The revised five-input random workflow was additionally exercised as:

```bash
python run_tmm_study.py \
  --layers 8 \
  --samples 25 \
  --min-thickness 32 \
  --max-thickness 68 \
  --decomposition-samples 10
```

It created 25 independent eight-layer structures in the requested thickness
interval, evaluated 271 wavelengths, exported all five CSV files, and completed
the decomposition on exactly 10 structures.  The largest stored energy-balance
residual was `2.9802322387695312e-08`; this is consistent with the dataset's
float32 storage.  The CSVs reproduced the source arrays within their written
decimal precision, and `workflow_summary.json` recorded their shapes, hashes,
sizes, and row orientation.

## Repository-package checks

The GitHub-ready release was installed in a clean virtual environment using its
`pyproject.toml`. All three console entry points were resolved:

- `run-tmm-study`;
- `generate-tmm-dataset`;
- `tmm-error-decomposition`.

The installed `run-tmm-study` command completed a 12-sample, four-layer random
study using a 31–69 nm thickness interval and five decomposition samples. The
audit confirmed the design and response shapes, requested thickness bounds,
five-file CSV manifest, and decomposition output. A standard, non-editable
Python wheel was also built successfully. `CITATION.cff` and the GitHub Actions
workflow both passed YAML parsing.

When a wheel is installed without the repository's full `tests/` directory,
the main command runs embedded Fresnel-interface, energy-conservation, and
independent-recursion checks rather than silently reporting an empty test suite.

The repository workflow is configured to repeat the unit tests and a command-
line smoke study on Python 3.10, 3.11, 3.12, and 3.13. These jobs will run on
GitHub after the repository is uploaded; local validation does not claim that a
remote GitHub Actions run has already occurred.

For a generated 100-sample, eight-layer lossless smoke dataset, the largest
double-precision residual in `R + T + A = 1` was
`1.1102230246251565e-16`.

## Regression against the uploaded dataset

The Python legacy emulator was evaluated for the first structure in
`SiO2_TiO2_8_layer_50K_200_points_DS.csv` on the exact 250–1050 THz MATLAB
frequency grid and compared with the corresponding uploaded response column.

- maximum absolute difference: `8.3828755e-06`
- spectral RMSE: `3.4800494e-06`

This is consistent with decimal truncation in the stored CSV and confirms that
the legacy emulator captures the uploaded MATLAB response.

## Initial error-decomposition pilot on thesis designs

The pilot used 1,000 seeded samples selected from the uploaded eight-layer
design set, evaluated from 430 to 700 nm in 1 nm steps.  Values below are the
mean per-spectrum RMSE between consecutive response definitions:

| Correction | Mean RMSE |
| --- | ---: |
| field amplitude → squared amplitude | 0.23459 |
| squared amplitude → exit-flux-normalized power | 0.38397 |
| semi-infinite last material → finite last layer plus air exit | 0.18427 |
| legacy silica interpretation → corrected constant silica index | 0.11459 |
| constant indices → wavelength-dependent indices | 0.25601 |

The cumulative mean RMSE between the uploaded amplitude definition and the final
dispersive air–multilayer–air power transmittance was `0.23196`.  Cumulative and
incremental values are not additive because spectral changes can partially
cancel.

A +1 nm perturbation of the last layer produced:

- legacy mean spectral RMSE: exactly `0.0`;
- corrected mean spectral RMSE: `0.009783`;
- corrected maximum spectral RMSE in the pilot: `0.016226`.

These pilot values are sufficiently large to justify a full paired analysis
across all seven multilayer datasets.  They are not yet final paper statistics.
