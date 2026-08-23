# Final surrogate-matrix analysis

## Audit result

- Jobs parsed: 70/70.
- Log warnings or tracebacks: 0.
- Maximum absolute MSE-decomposition closure residual: 2.776e-17.
- Practical plateau criterion passed by 39/70 jobs.
- Within every layer count, the corrected target, design, split, selected indices, software version, GPU model, and controlled protocol are identical across labels and seeds.

## Cross-layer results

| Layers | Legacy RMSE vs corrected | Corrected RMSE | Label floor | Error reduction |
|---:|---:|---:|---:|---:|
| 8 | 0.2359 ± 0.0001 | 0.0053 ± 0.0002 | 0.2359 | 97.75% ± 0.09% |
| 10 | 0.2620 ± 0.0002 | 0.0088 ± 0.0003 | 0.2621 | 96.64% ± 0.12% |
| 12 | 0.2676 ± 0.0003 | 0.0136 ± 0.0013 | 0.2674 | 94.93% ± 0.49% |
| 14 | 0.2713 ± 0.0007 | 0.0181 ± 0.0002 | 0.2711 | 93.33% ± 0.09% |
| 16 | 0.2748 ± 0.0006 | 0.0257 ± 0.0006 | 0.2748 | 90.66% ± 0.22% |
| 18 | 0.2755 ± 0.0005 | 0.0312 ± 0.0004 | 0.2756 | 88.68% ± 0.13% |
| 20 | 0.2770 ± 0.0006 | 0.0391 ± 0.0007 | 0.2774 | 85.87% ± 0.23% |

Every one of the 35 paired seed-by-layer comparisons favors the corrected labels. The legacy model's corrected-physics error remains close to the label-definition floor even though it fits its own labels accurately.

## Interpretation limits

- Final-layer RMS sensitivity magnitude recovery is not the same as exact samplewise sensitivity recovery. Report magnitude ratio, cosine similarity, and normalized change error together.
- The increase of corrected-model RMSE with layer count is evidence of greater surrogate difficulty under this fixed architecture and training protocol. It is not, by itself, proof of intrinsic physical dimensionality.
- The validation is internal to the corrected transfer-matrix formulation and its physical consistency checks. Without independent full-wave simulations or experiments, do not claim independent FDTD or experimental validation.
- The five training seeds quantify optimization variability for fixed datasets and splits; they do not represent independently generated physical datasets.

## Files

Tables are stored as CSV files, exact audit results as JSON, and all figures as both 300-dpi PNG and vector PDF.
