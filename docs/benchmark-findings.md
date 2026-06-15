# Proof-of-Concept Benchmark: Findings

A small **controlled, equal-budget** experiment that complements the paper's
cross-study synthesis. It is a reproducible sanity check of the method-selection
guidance — not a method ranking at scale (community suites such as PDEBench and
PINNacle serve that role).

- Code: [`../benchmark/benchmark_suite.py`](../benchmark/benchmark_suite.py)
- Raw results: [`../benchmark/benchmark_results.csv`](../benchmark/benchmark_results.csv)
- Exact budget: [`../benchmark/benchmark_config.json`](../benchmark/benchmark_config.json)
- Figures below: regenerate with [`../benchmark/make_figures.py`](../benchmark/make_figures.py)

## Setup

Three canonical PDEs spanning the low-, moderate-, and high-spectral-complexity
regions of the [PDE Complexity Matrix](pde-complexity-matrix.md):

| PDE | Task | Reference solution |
|---|---|---|
| Burgers 1D ($\nu=0.01/\pi$) | single-instance + operator ($u_0 \mapsto u$) | exact Cole–Hopf via Gauss–Hermite quadrature |
| Darcy 2D ($-\nabla\cdot(a\nabla u)=1$) | single-instance + operator ($a \mapsto u$) | 4×-refined finite-difference |
| Helmholtz 2D ($a_1=a_2=6$, $k=1$) | single-instance | analytic |

All solution-level methods share one budget (8,000 Adam iterations, 4,096
collocation points, cosine decay); all operator methods share another (300 epochs,
120 or 30 labelled samples). Three seeds; metrics are relative $L^2$ error,
training/inference time, residual evaluations, parameter count, and peak GPU
memory. The full run completes in under one hour on a single consumer GPU
(RTX 3060).

## Headline figures

**Accuracy across taxonomy quadrants** (red dashed line = relative error of 1.0,
i.e. complete failure):

![Accuracy by method](../benchmark/figures/accuracy_by_method.png)

**Accuracy vs. training cost** (lower-left is better; classical solver placed at a
training-time floor since it has no training phase):

![Accuracy vs cost](../benchmark/figures/accuracy_vs_cost.png)

**When do PDE residuals help an operator?**

![PINO data efficiency](../benchmark/figures/pino_data_efficiency.png)

## Four findings

1. **Classical solvers win single-instance forward problems.** Finite difference
   is the most accurate and cheapest option on every single-instance forward task
   tested — confirming that the case for neural solvers rests on inverse problems,
   high dimensions, and many-query amortization, not on forward-solve speed.

2. **Failure modes follow the Complexity Matrix, and remedies are
   mechanism-specific.** On high-spectral-complexity Helmholtz, the vanilla PINN
   fails outright (relative error $3.5 > 1$); the **Fourier-feature** variant —
   the remedy matched to the spectral-bias mechanism — recovers $2.5\times10^{-2}$
   under the identical budget. The domain-decomposition variant, whose mechanism
   targets multiscale stiffness rather than spectral bias, also fails ($2.6$).

3. **Operators amortize as expected.** Training costs tens of seconds but inference
   runs in milliseconds per unseen instance; FNO degrades only mildly when the
   labelled set shrinks from 120 to 30 on Burgers ($1.9\times10^{-2} \to
   2.3\times10^{-2}$).

4. **Physics regularization is regime-dependent.** On **Darcy**, PINO trained with
   only 30 labelled samples ($1.9\times10^{-1}$) matches an FNO trained with 120
   ($1.8\times10^{-1}$), versus $2.9\times10^{-1}$ for the data-matched FNO — the
   residual substitutes for roughly a 4× larger dataset. On **Burgers**, where the
   finite-difference residual is inaccurate near the under-resolved shock, the same
   construction *hurts*, leaving PINO ($2.0\times10^{-1}$) an order of magnitude
   behind the data-only FNO ($2.3\times10^{-2}$). **The value of hybrid training is
   bounded by the quality of the discretized residual.**

## Limitations

Budgets are modest, architectures use shared defaults without per-method tuning,
the FBPINN implementation is a simplified fixed-window variant, and three problems
cannot represent the full PDE landscape. The conclusions are **directional** and
corroborate — rather than replace — the cross-study synthesis.

See also: [PDE Complexity Matrix](pde-complexity-matrix.md) ·
[Training pathologies](training-pathologies.md)
