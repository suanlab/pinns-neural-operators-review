# Supplementary Repository — PINNs & Neural Operators: A Unified Taxonomy and Systematic Review

Companion repository for the review article *"Physics-Informed Neural Networks
and Neural Operators for PDEs: A Unified Taxonomy and Systematic Review"*
(submitted to *Neural Networks*, manuscript NEUNET-D-26-02732).

## Contents

| File | Description |
|------|-------------|
| `prisma_core_studies.csv` | 60-study PRISMA-screened methodological core set (Supplementary Table S1) |
| `extended_synthesis_corpus.csv` | 155-paper contextual corpus used for the broader cross-study synthesis (Supplementary Table S2) |
| `complexity_scoring_table.csv` | PDE Complexity Matrix scoring rubric (Supplementary Table S3) |
| `benchmark_suite.py` | Proof-of-concept unified benchmark (Supplementary File S1) |
| `benchmark_results.csv` | Results of the full benchmark run reported in the manuscript |
| `benchmark_config.json` | Exact budget configuration used for the reported run |

## Proof-of-concept unified benchmark

`benchmark_suite.py` compares representative methods from each quadrant of the
manuscript's two-dimensional taxonomy on three canonical PDEs under a single
documented equal-budget protocol:

- **Burgers 1D** (ν = 0.01/π) — classical FD (upwind), PINN, FBPINN-lite,
  FNO, DeepONet, PINO (operator task: initial condition → space-time field).
  Reference: exact Cole–Hopf solution via Gauss–Hermite quadrature.
- **Darcy 2D** (−∇·(a∇u) = 1, log-normal coefficient fields) — classical FD,
  PINN (single instance), FNO, DeepONet, PINO (operator task: a → u).
  Reference: 4×-refined FD solution.
- **Helmholtz 2D** (a₁ = a₂ = 6, k = 1) — classical FD, PINN,
  Fourier-feature PINN, FBPINN-lite. Reference: analytic solution.

Reported metrics: relative L2 error, training time, inference time, number of
pointwise PDE-residual evaluations during training, and parameter count.
Neural methods are run over 3 seeds (mean ± std). All budgets (iterations,
collocation counts, epochs, sample sizes, learning rates) are fixed in one
`Budget` dataclass and dumped to `benchmark_config.json` for every run.

### Reproducing

```bash
pip install -r requirements.txt
python benchmark_suite.py          # full run (CPU-only: ~1–2 h)
python benchmark_suite.py --smoke  # quick pipeline check (~1 min)
```

The script is CPU-runnable by design so that results can be reproduced without
specialized hardware. Built-in sanity checks validate the Burgers Cole–Hopf
reference against the initial condition and the Helmholtz FD solver against
the analytic solution before any training begins.

### Scope

This benchmark is intentionally a *proof of concept*: it provides a minimal
controlled, equal-budget sanity check of the manuscript's method-selection
guidance on canonical problems. It is not a substitute for community-scale
benchmark suites (PDEBench, PINNacle), and the manuscript discusses its
limitations explicitly.
