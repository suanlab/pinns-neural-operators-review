# The Two-Dimensional Taxonomy

The central organizing idea of the review is that the neural-PDE literature is
best understood along **two orthogonal axes** that prior surveys often conflate
into a single "PINNs vs. neural operators" spectrum.

| | | |
|---|---|---|
| | **Solution-level** (approximate $u$ for one PDE instance) | **Operator-level** (learn $\mathcal{G}: a \mapsto u$ across a family) |
| **Physics-informed** (supervision from the governing equations) | **Q-I — Classical PINNs**<br>PINN, XPINN, VPINN, FBPINN, hp-PINN, hard-constraint PINNs, Deep Ritz, DGM | **Q-II — Physics-informed operators**<br>PINO, PI-DeepONet, PI-FNO |
| **Data-driven** (supervision from input/output data) | **Q-III — Data-driven surrogates**<br>snapshot-regression nets, ROM / ResNet surrogates | **Q-IV — Data-driven operators**<br>FNO, DeepONet, GNO, GINO, Transolver |

Hybrid methods (e.g. PINO) occupy the continuum between the data-driven and
physics-informed rows rather than a discrete cell.

## Axis 1 — Representation level (*what* is learned)

- **Solution-level** methods approximate the solution $u(x,t)$ of a *specific*
  PDE instance. The trained model is tied to particular parameters, boundary
  conditions, and geometry; a new instance requires retraining.
- **Operator-level** methods learn the map $\mathcal{G}: a \mapsto u$ from input
  functions (coefficients, forcings, initial conditions) to solutions, and
  generalize across an entire PDE *family*. Once trained, inference for a new
  instance is near-instantaneous.

## Axis 2 — Training paradigm (*how* it is trained)

A method is classified by the **primary source of its training signal**:

- **Physics-informed** — dominant supervision comes from the governing equations
  themselves, whether enforced in **strong form** (pointwise residual
  collocation), **weak form** (Galerkin projection onto test functions), or
  **variational form** (energy-functional minimization).
- **Data-driven** — dominant supervision comes from input/output pairs produced
  by classical solvers or measurements.

This criterion is deliberately **agnostic to the functional form of the loss**;
what matters is whether the signal originates from the PDE or from data. The
axis is a **continuum** whose endpoints the two labels mark — hybrids sit in
between.

> **Why Deep Ritz and DGM are physics-informed (Q-I), not data-driven.**
> Deep Ritz minimizes the variational *energy functional* of the PDE and DGM
> minimizes a strong-form *residual*. In both cases the training signal is
> derived from the governing equations, so under the supervision-source
> criterion they belong in the physics-informed column — a correction made in
> revision after reviewers flagged the earlier placement.

## An error-decomposition reading

The two families are complementary operating points on the same error budget
(approximation + optimization + generalization):

- **Solution-level physics-informed** methods fit each instance directly, so they
  have essentially no generalization term; their budget is **optimization-error
  dominated** (ill-conditioning, spectral bias, loss imbalance). This is why most
  of the PINN literature is about optimization and representation remedies.
- **Data-driven operators** invert the profile: training is benign supervised
  regression, so optimization error is small, but the **generalization term**
  over a distribution of input functions dominates — hence their characteristic
  failures are out-of-distribution degradation and physics violation.
- **Hybrids (PINO)** trade one term for the other: the residual penalty reduces
  generalization error at the price of reintroducing the optimization difficulty
  of the residual.

See also: [PDE Complexity Matrix](pde-complexity-matrix.md) ·
[Method families](method-families.md) ·
[Training pathologies](training-pathologies.md)
