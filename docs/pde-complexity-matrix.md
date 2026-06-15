# PDE Complexity Matrix

The PDE Complexity Matrix scores a PDE's **intrinsic difficulty** on two axes and
uses the position to suggest which taxonomy quadrant is most appropriate. It is a
*decision-support prior*, not a deterministic classifier.

- **Nonlinearity / coupling** axis — correlates with the Péclet number, the
  stiffness ratio of reaction-diffusion systems, and field coupling.
- **Multiscale / spectral** axis — correlates with the mesh Reynolds number, the
  Helmholtz wavenumber $k$, and the spectral bandwidth of the solution.

Scores are coarse (1–5 integers) by design: they trade quantitative precision for
cross-family comparability. The machine-readable rubric is in
[`../data/complexity_scoring_table.csv`](../data/complexity_scoring_table.csv).

## Scoring rubric

| Score | Nonlinearity / coupling | Multiscale / spectral |
|:---:|---|---|
| **1** | Linear scalar PDE; no nonlinear source; no cross-field coupling | Smooth low-frequency solution; no sharp gradients or boundary layers |
| **2** | Mild nonlinearity or weak coefficient variation; effectively single-field | Moderate gradients; one dominant scale with limited stiffness |
| **3** | Clear nonlinear transport/reaction term or modest field coupling | Several active scales; localized steep fronts or moderate oscillation |
| **4** | Strong nonlinear interaction, stiff source terms, or discontinuity formation | Pronounced multiscale structure, shocks, or rapidly varying oscillations |
| **5** | Fully coupled multivariate nonlinear system with constraints or saddle structure | Turbulence-like spectra, very high wavenumber content, dense cross-scale interactions |

## Worked examples

| PDE | Nonlinearity | Multiscale | Position | Suggested methods |
|---|:---:|:---:|:---:|---|
| **Burgers** ($\nu=0.01/\pi$) | 3 (scalar quadratic convection) | 4 (finite-time shock) | (3, 4) | XPINN/FBPINN for shock resolution, or PINO for family-level learning |
| **Helmholtz** ($k=50$) | 1 (linear, uncoupled) | 5 (broadband, high wavenumber) | (1, 5) | Fourier-feature PINN, SIREN, FNO, or domain decomposition |
| **Incompressible Navier–Stokes** (Re=1000) | 5 (3-field coupled, quadratic) | 5 (transitional/turbulent) | (5, 5) | Operator-level (PINO, FNO) with physics regularization; vanilla PINNs typically fail |

## Sensitivity of the recommendation

Because the rubric discretizes continuous properties, adjacent scores are
uncertain. Two design features make recommendations robust to $\pm 1$
perturbations:

1. Recommendations attach to score **bands** (low $\le 2$, moderate 3–4,
   high $\ge 4$), not individual cells.
2. The recommendation sets of neighboring bands **overlap** (e.g. XPINN/FBPINN
   appear in both the moderate and high bands).

A $\pm 1$ check on the worked examples changes only the Burgers case (nonlinearity
$3\to2$), and only by *adding* the classical-PINN option — it does not remove the
decomposition-based recommendations. For genuinely borderline problems, consult
the **union of the two adjacent recommendation sets**, trying the cheaper option
first.

## What the matrix does *not* capture

The two axes describe the PDE, not the deployment context. The following enter
the decision pipeline elsewhere (the method-selection flowchart and recommendation
matrix in the paper), and are deliberately excluded from the matrix:

- **Geometric complexity** and mesh structure
- **Constraint strictness** (how exactly conservation/BCs must hold)
- **Data availability** and noise
- **Family-level generalization** needs (single instance vs. many-query)
- **Training-distribution structure** — operator generalization degrades near
  bifurcations and phase transitions even when the matrix score is unchanged, so
  operator deployment needs a separate out-of-distribution coverage check.

See also: [Taxonomy](taxonomy.md) · [Method families](method-families.md) ·
[Benchmark findings](benchmark-findings.md)
