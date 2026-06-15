# Proof-of-Concept Unified Benchmark — Supplementary File S1

A small **equal-budget** comparison of representative methods from each
[taxonomy](../docs/taxonomy.md) quadrant on three canonical PDEs. It is a
reproducible sanity check of the paper's method-selection guidance, **not** a
large-scale ranking (use PDEBench / PINNacle for that).

➡ **Narrative interpretation with figures: [../docs/benchmark-findings.md](../docs/benchmark-findings.md)**

## Files

| File | Description |
|---|---|
| `benchmark_suite.py` | Full benchmark (problems, methods, training, metrics) |
| `make_figures.py` | Generates the figures in `figures/` from the results CSV |
| `benchmark_config.json` | Exact budget configuration of the reported run |
| `benchmark_results.csv` | Raw results reported in the paper (Table 20) |
| `figures/` | Generated plots |

## Reproduce

```bash
pip install -r ../requirements.txt          # numpy, scipy, torch
python benchmark_suite.py                    # full run: ~50 min on an RTX 3060, CPU also works
python benchmark_suite.py --smoke            # quick pipeline check (~1 min)
python make_figures.py                       # regenerate figures from benchmark_results.csv
```

Runs on GPU if available, otherwise CPU. Built-in sanity checks validate the
Burgers Cole–Hopf reference against the initial condition and the Helmholtz
finite-difference solver against the analytic solution before any training begins.

## What is measured

Problems × methods:

- **Burgers 1D** ($\nu=0.01/\pi$) — Classical FD, PINN, FBPINN-lite, FNO, DeepONet, PINO
- **Darcy 2D** ($-\nabla\cdot(a\nabla u)=1$) — Classical FD, PINN, FNO, DeepONet, PINO
- **Helmholtz 2D** ($a_1=a_2=6$, $k=1$) — Classical FD, PINN, FF-PINN, FBPINN-lite

Metrics (3 seeds, mean ± std): relative $L^2$ error, training time, inference
time, pointwise residual evaluations, parameter count, peak GPU memory.

References: Burgers uses the exact Cole–Hopf solution (Gauss–Hermite quadrature);
Darcy uses a 4×-refined finite-difference solution; Helmholtz uses the analytic
manufactured solution.

## Results (mean relative $L^2$ error)

| PDE | Classical FD | PINN | FF/FBPINN | FNO (120) | FNO (30) | DeepONet (120) | PINO (30) |
|---|---|---|---|---|---|---|---|
| Burgers | 2.7e-2 | 9.0e-2 | 2.2e-1 | **1.9e-2** | 2.3e-2 | 1.2e-1 | 2.0e-1 |
| Darcy | **1.8e-2** | 7.6e-1 | — | 1.8e-1 | 2.9e-1 | 4.6e-1 | 1.9e-1 |
| Helmholtz | **7.4e-3** | 3.5e0 | 2.5e-2 (FF) / 2.6e0 (FB) | — | — | — | — |

See [benchmark-findings.md](../docs/benchmark-findings.md) for interpretation.

## Scope and limitations

Modest budgets, shared default architectures (no per-method tuning), a simplified
fixed-window FBPINN, and only three PDEs. Conclusions are directional and
corroborate the paper's cross-study synthesis rather than replacing community
benchmarks.
