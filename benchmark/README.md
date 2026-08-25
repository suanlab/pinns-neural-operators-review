# Proof-of-Concept Unified Benchmark — Supplementary File S1

A small **equal-budget** comparison of representative methods from each
[taxonomy](../docs/taxonomy.md) quadrant on three canonical PDEs. It is a
reproducible sanity check of the paper's method-selection guidance, **not** a
large-scale ranking (use PDEBench / PINNacle for that).

➡ **Narrative interpretation with figures: [../docs/benchmark-findings.md](../docs/benchmark-findings.md)**

## Files

| File | Description |
|---|---|
| `benchmark_suite.py` | Core benchmark (problems, methods, training, metrics) |
| `make_figures.py` | Generates the core-benchmark figures from `benchmark_results.csv` |
| `experiments.py` | Four extended comparative experiments (resolution transfer, OOD, data efficiency, spectral bias) |
| `make_experiment_figures.py` | Generates the extended-experiment figures from `exp*.csv` |
| `benchmark_config.json` | Exact budget configuration of the reported core run |
| `benchmark_results.csv` | Raw core results (paper Table 20) |
| `exp1_resolution.csv`, `exp2_ood.csv`, `exp3_data_efficiency.csv`, `exp4_spectral_bias.csv` | Raw extended-experiment results (paper §8.6) |
| `figures/` | Generated plots (core + extended) |

## Reproduce

```bash
pip install -r ../requirements.txt          # numpy, scipy, torch, matplotlib, pandas
python benchmark_suite.py                    # core run: ~50 min on an RTX 3060, CPU also works
python make_figures.py                       # core figures from benchmark_results.csv
python experiments.py                        # 4 extended experiments (§8.6): ~90 min on RTX 3060
python make_experiment_figures.py            # extended-experiment figures from exp*.csv
python benchmark_suite.py --smoke            # quick pipeline check (~1 min)
python experiments.py --smoke               # quick pipeline check (~1 min)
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

## Results (mean relative $L^2$ error, matched-iteration protocol)

| PDE | Classical FD | PINN | FF/FBPINN | FNO (120) | FNO (30) | DeepONet (120) | PINO (30) |
|---|---|---|---|---|---|---|---|
| Burgers | 2.7e-2 | 9.0e-2 | 2.2e-1 | **1.3e-2** | 1.4e-2 | 1.2e-1 | 1.2e-1 |
| Darcy | **1.8e-2** | 7.6e-1 | — | 1.6e-1 | 2.7e-1 | 4.6e-1 | 1.9e-1 |
| Helmholtz | **7.4e-3** | 3.5e0 | 2.5e-2 (FF) / 2.6e0 (FB) | — | — | — | — |

A second, **matched wall-clock** protocol (`timematched.py`: 100 s per
solution-level method, 25 s per operator method on the same GPU) is reported in
`benchmark_results_timematched.csv`; no qualitative conclusion reverses between
the two protocols.

See [benchmark-findings.md](../docs/benchmark-findings.md) for interpretation.

## Scope and limitations

Modest budgets, shared default architectures (no per-method tuning), a simplified
fixed-window FBPINN, and only three PDEs. Conclusions are directional and
corroborate the paper's cross-study synthesis rather than replacing community
benchmarks.
