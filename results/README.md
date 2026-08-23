# Tracked paper results

`physics_decomposition/` contains the compact seven-layer-count audit of the
legacy-to-corrected TMM definition chain. `surrogate_study/` contains the final
70-job matched-label analysis, including replicate summaries, spectral errors,
mechanistic diagnostics, and publication figures.

Run the repository-level verifier before using these files:

```bash
python analysis/verify_release.py
```

`CHECKSUMS.sha256` covers every publication result in both directories. The
tracked outputs should be treated as immutable release evidence. Regenerated
figures belong in a separate output directory unless a documented analysis
change requires a new release.
