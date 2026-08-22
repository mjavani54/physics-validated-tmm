# Output schema

All two-dimensional arrays use samples as rows.

| Filename | Dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `thickness_nm.npy` | float32 | `(samples, layers)` | finite layer thicknesses in nm |
| `R.npy` | float32 | `(samples, wavelengths)` | power reflectance |
| `T.npy` | float32 | `(samples, wavelengths)` | power transmittance |
| `A.npy` | float32 | `(samples, wavelengths)` | absorptance computed as `1-R-T` |
| `wavelength_nm.npy` | float64 | `(wavelengths,)` | wavelength grid in nm |
| `split.npy` | uint8 | `(samples,)` | 0=train, 1=validation, 2=test |
| `source_sample_index.npy` | int64 | `(samples,)` | optional original indices for paired runs |

CSV files are numeric and headerless:

- `design_parameters_nm.csv` mirrors `thickness_nm.npy`;
- `reflection.csv` mirrors `R.npy`;
- `transmission.csv` mirrors `T.npy`;
- `wavelength_nm.csv` maps response columns to wavelength;
- `split.csv` mirrors `split.npy`.

The `metadata.json` file records the geometry, material sequence, wavelength
grid, design source, random seed, array orientation, physical conventions, and
SHA-256 hashes of the NumPy arrays. `workflow_summary.json` records shape,
finite-value, range, split, energy-balance, CSV-manifest, and decomposition
information.

The CSV files use decimal text and can differ from the binary NumPy values at
the final written digit. Use the NumPy arrays for exact reproducibility.
