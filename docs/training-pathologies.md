# Training Pathologies: Root Causes and Remedies

A recurring theme of the review is that **method failure is not random** — it
usually follows one of three scenarios, each mapping to a different class of
remedy. Applying the wrong remedy class (e.g. a spectral fix to an
optimization-dominated failure) is a common source of disappointing results and
of apparent contradictions between studies.

## Three failure scenarios

1. **Optimization-dominated** — the PDE is manageable, but strong-form training
   stalls because gradients are ill-conditioned or loss terms are imbalanced.
2. **Representation-dominated** — the model class cannot stably capture shocks,
   boundary layers, or interacting scales even with perfect optimization.
3. **Distribution-dominated** — the model fits the benchmark distribution but
   degrades when geometry, coefficients, or rollout horizon shift.

## Root-cause → remedy map

| Failure mode | Root cause (mechanism) | Remedy classes | What is resolved | Remaining limits / regime |
|---|---|---|---|---|
| **Gradient pathology, loss imbalance** | Ill-conditioned loss from high-order operators; mismatched per-term gradient scales (NTK eigenvalue spread) | NTK-aware / uncertainty weighting; conflict-aware updates (Dual Cone); hard BC encoding | Balanced descent across loss terms; removes BC–residual scale conflict | Does not change the representable function class; extreme stiffness (high Péclet/Reynolds) persists |
| **Spectral bias** | NTK eigenvalues decay with frequency, so low modes are learned first | Fourier features, SIREN, wavelet / multiresolution embeddings | Shifts the trainable band upward | Frequency content must be roughly known a priori; broadband/turbulent spectra remain hard |
| **Multiscale stiffness** | Wide spread of active PDE eigenvalues couples scales in one global network | Domain decomposition (XPINN, FBPINN); hp-refinement | Localizes scales; improves per-subdomain conditioning | Interface terms add loss components; subdomain count grows with dimension |
| **Sampling sensitivity** | High-variance Monte-Carlo residual estimates near sharp features | RAR / adaptive sampling; importance weighting | Concentrates points where the residual is large | Adaptive feedback can chase noise; seed/schedule dependence demands protocol control |
| **Physics violation, OOD fragility** (operator-level) | Purely data-driven supervision encodes no PDE structure | Physics-informed operator training (PINO, PI-DeepONet); structure-preserving architectures | Improves in-distribution physical fidelity; partial OOD robustness | Inherits hybrid multi-objective conflict; OOD generalization remains open |

## The cost of hybridization (PINO)

Adding a PDE residual to an operator is **not** a guaranteed synergy. It transfers
PINN-style optimization difficulty to the operator setting: high-order derivatives
and ill-conditioning return, $L_{\text{op}}$ and $L_{\text{res}}$ gradients can
conflict, and the loss weights must now balance across an entire function family.
When data and the discretized residual disagree (noisy labels, coarse-grid
residual, model misspecification), the hybrid can underperform **both** a pure
PINN and a pure FNO at equal budget.

The [benchmark](benchmark-findings.md) shows both regimes directly: on **Darcy**
(accurate residual) PINO with 30 labels matches an FNO trained with 120; on
**Burgers** (shock-corrupted residual) the same construction falls an order of
magnitude behind the data-only FNO.

## Why reported results disagree across studies

When two papers reach opposite conclusions about the same method pair, check these
before assuming a genuine contradiction:

1. **Asymmetric tuning effort** — proposed method tuned heavily, baselines at defaults.
2. **Mismatched budgets** — different iterations, network sizes, or hardware.
3. **Reference-solution quality** — under-resolved references distort errors near shocks/boundary layers.
4. **Selective problem reporting** — only favorable PDE regimes shown.

See also: [Taxonomy](taxonomy.md) · [Benchmark findings](benchmark-findings.md)
