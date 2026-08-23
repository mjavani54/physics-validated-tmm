# Data availability and repository policy

## Included in Git

The repository tracks the compact information required to inspect the final
claims and recreate the paper figures:

- cross-layer physics summaries, confidence intervals, and audit metadata;
- the complete 70-job scalar surrogate audit;
- wavelength-resolved aggregate RMSE and permutation-importance tables;
- final PNG and vector PDF figures;
- scripts, tests, environment metadata, and provenance hashes.

These files are under `results/` and are small enough for ordinary GitHub
version control.

## Deliberately excluded

The following generated artifacts are not committed:

- full `R.npy`, `T.npy`, and `A.npy` spectral matrices;
- reflection and transmission CSV exports, which can exceed 1 GB;
- neural-network checkpoints (`best_model.pt`);
- per-job diagnostic arrays and duplicated intermediate labels;
- local logs, caches, and virtual environments.

Omitting these files keeps the source repository reviewable. It does not mean
that they are unnecessary for a from-scratch rerun. The exact generation and
training commands are recorded in `docs/PAPER_REPRODUCIBILITY.md`.

## Archiving the full research data

Before publication, place the immutable raw-data release in a research-data
repository such as Zenodo, OSF, or the institution's repository. Include:

1. the seven completed dataset directories;
2. the complete 70-job surrogate matrix, including checkpoints and logs;
3. the compact analysis directories;
4. a SHA-256 manifest and the software release tag used to generate them.

Add the assigned DOI to `README.md` and `CITATION.cff`; do not invent a
placeholder DOI. Until an archive is public, the defensible statement is that
the full generated data are available from the authors on reasonable request.

## Expected dataset layout

Each TMM dataset directory contains `thickness_nm.npy`, `R.npy`, `T.npy`,
`A.npy`, `wavelength_nm.npy`, `split.npy`, `metadata.json`,
`workflow_summary.json`, and `decomposition/`. CSV exports may be retained in
the data archive but are not authoritative; the NumPy arrays preserve dtype and
shape without decimal conversion.
