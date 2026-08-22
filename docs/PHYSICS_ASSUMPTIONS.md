# Physics assumptions and validation boundary

## Geometry and fields

The default model is a coherent plane wave at normal incidence on a finite
alternating stack bounded by air on both sides. Layers are isotropic,
nonmagnetic, homogeneous, and laterally infinite. At normal incidence the TE
and TM power responses are identical.

The complex refractive-index convention is

```text
N = n - i k,  k >= 0
```

with the time convention implicit in the implemented characteristic matrix.
For real incident and exit indices, the reported power coefficients are

```text
R = |r|^2
T = (n_exit / n_incident) |t|^2
A = 1 - R - T
```

Every thickness supplied by the user corresponds to a finite layer. The exit
medium is separate and is air by default.

## Material models

- Fused silica: Malitson Sellmeier model, 210–3710 nm.
- TiO2: DeVore ordinary-ray bulk-rutile model, 430–1530 nm.

The strict default grid is therefore 430–700 nm. The program does not
extrapolate the DeVore model below 430 nm. A user-supplied measured TiO2 `n,k`
table may cover a different wavelength interval.

## What is numerically validated

- analytic empty-stack and single-interface limits;
- an analytic quarter-wave antireflection condition;
- lossless energy conservation;
- agreement of the characteristic-matrix reflectance with an independently
  implemented Fresnel recursion;
- equality of scalar and vectorized batch results;
- positive absorption for a passive lossy film;
- activation of the final finite layer, contrasted with the legacy model.

## What is not validated

The repository contains no FDTD, FEM, Lumerical, ellipsometry, or fabricated
device comparison. Agreement with these tests validates the equations and
implementation under the stated assumptions. It does not establish that bulk
rutile optical constants represent a particular deposited TiO2 film.
