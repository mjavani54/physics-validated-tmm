# Upload this repository using the GitHub website

## Recommended repository settings

- Repository name: `physics-validated-tmm`
- Description: `Validated TMM datasets and error decomposition for finite SiO2/TiO2 multilayers`
- Visibility: public when the manuscript and code are ready for public release;
  otherwise private during paper preparation
- Initialize with a README: **do not select this option**, because this package
  already contains a README
- Add `.gitignore`: **None**, because one is included
- Choose a license: **None**, because the MIT license is included

Suggested topics:

```text
nanophotonics, transfer-matrix-method, multilayer-optics, thin-films,
scientific-computing, reproducible-research, error-decomposition
```

## Website upload steps

1. Sign in to GitHub and select **New repository**.
2. Enter the settings above and create the empty repository.
3. Select **uploading an existing file**.
4. Extract this ZIP on your computer.
5. Open the extracted `physics-validated-tmm` folder and upload its **contents**,
   not the outer folder itself.
6. Include the hidden `.github` folder and `.gitignore` file. If the browser
   does not show hidden files, enable hidden-file display in the operating
   system first.
7. Use the commit message `Release physics-validated-tmm v1.3.0` and commit directly to
   `main`.
8. Open the **Actions** tab. The `tests` workflow should run automatically and
   all matrix jobs should pass.
9. Open **Releases**, create the tag `v1.3.0`, title it
   `Physics-Validated TMM v1.3.0`, and attach the original repository ZIP if
   desired.

Do not upload generated 200,000-sample datasets to the Git repository. They are
too large for ordinary source control. Archive final datasets separately in a
research-data repository such as Zenodo and link their DOI from the README.

## Before making the repository public

- replace or supplement the software citation after a Zenodo DOI is assigned;
- add the associated paper citation after the manuscript is public;
- confirm that no unpublished datasets or personally identifying local paths
  are present;
- verify the GitHub Actions tests are green;
- create a fixed release rather than citing the moving `main` branch.
