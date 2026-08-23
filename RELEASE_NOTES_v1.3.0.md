# Physics-Validated TMM v1.3.0

This paper-supporting release combines the validated finite-stack TMM,
controlled error decomposition, matched surrogate workflow, final compact
results, and reproducibility documentation in one GitHub-ready package.

## Verified study assets

- seven physics datasets summarized at N = 8, 10, 12, 14, 16, 18, and 20;
- 70 completed surrogate jobs across two labels and five seeds;
- no tracebacks or warnings in the final surrogate audit;
- maximum absolute exact-MSE closure residual of `2.776e-17`;
- all 35 paired seed-by-layer comparisons favor corrected labels;
- final tables and figures in `results/`.

Large raw arrays and model checkpoints are intentionally excluded from the Git
repository. See `docs/DATA_AVAILABILITY.md` for the archival plan and
`docs/PAPER_REPRODUCIBILITY.md` for the exact rerun procedure.

The validation remains internal to the stated TMM assumptions. This release
does not claim independent Lumerical, FDTD, FEM, or experimental agreement.
