# Contributing

Contributions that improve correctness, validation, documentation, or
reproducibility are welcome.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python analysis/verify_release.py
```

## Requirements for scientific changes

A change to the optical solver or material models must include:

1. a clear statement of the physical convention and geometry;
2. an analytic test or comparison with an independent formulation;
3. an energy-balance check where applicable;
4. a primary citation for any new optical-property model;
5. a range guard that prevents unsupported extrapolation;
6. updated documentation and validation notes.

Do not weaken tolerances merely to make a failing numerical test pass. Explain
and justify any tolerance change.

## Pull requests

- Keep generated datasets and large CSV/NumPy outputs out of the repository.
- Run the complete unit-test suite before opening the pull request.
- Describe whether the change affects physics, numerical behavior, file schema,
  or only documentation.
- Do not describe a result as experimentally, FDTD-, FEM-, or
  Lumerical-validated unless supporting data and reproducible procedures are
  included.
