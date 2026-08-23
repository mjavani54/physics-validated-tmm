# Release checklist

- [ ] Run `python -m unittest discover -s tests -v`.
- [ ] Run `python analysis/verify_release.py`.
- [ ] Regenerate figures with `analysis/reproduce_paper_figures.py` and inspect them.
- [ ] Confirm that author names and citation metadata are correct.
- [ ] Confirm that no manuscript draft, reviewer material, credentials, or private data are present.
- [ ] Upload the contents of the extracted folder, including `.github/` and `.gitignore`.
- [ ] Wait for the GitHub Actions workflow to pass.
- [ ] Create the immutable tag and release `v1.3.0`.
- [ ] Archive the large raw data separately and add its DOI when available.
- [ ] Add the associated paper citation only after it has a stable public record.
