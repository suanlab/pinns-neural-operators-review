# Reading Guide

How to navigate the review and this companion repository, depending on what you
need.

## The paper at a glance

| Section | Topic |
|---|---|
| 1 | Introduction, contributions, PRISMA protocol |
| 2 | Historical foundations (1988–2019) |
| 3 | Background: PDEs, function-space view, PINN loss |
| 4 | **Two-dimensional taxonomy** + PDE Complexity Matrix |
| 5 | Solution-level methods (PINN variants, weak forms, constraints) |
| 6 | Operator-level methods (DeepONet, FNO, PINO, theory) |
| 7 | Benchmarks, evaluation protocol, **proof-of-concept benchmark** |
| 8 | Comparison with classical numerical methods |
| 9 | Challenges (pathologies, geometry, high-D), cross-study synthesis |
| 10 | Emerging directions (diffusion solvers, foundation models, geometry-aware operators) |
| 11 | Conclusion |

## Suggested paths

- **"I'm new to physics-informed ML."**
  [Taxonomy](taxonomy.md) → paper §3 (background) → §5 (classical PINNs) →
  [Training pathologies](training-pathologies.md).

- **"I need to pick a method for my PDE."**
  [PDE Complexity Matrix](pde-complexity-matrix.md) → [Method families](method-families.md)
  → paper §7 recommendation matrix and decision flowchart →
  [Benchmark findings](benchmark-findings.md).

- **"I work on neural operators."**
  [Method families](method-families.md) (operator section) → paper §6 → §10
  (foundation models, geometry-aware operators) → [Benchmark findings](benchmark-findings.md).

- **"I care about reproducibility / evaluation."**
  paper §7 (protocol) → [Benchmark findings](benchmark-findings.md) →
  [`../benchmark/`](../benchmark/) (run it yourself) → [`../data/`](../data/).

## The evidence base

The synthesis rests on a **60-study PRISMA-screened core set** plus a
**155-paper contextual corpus** (2018–2025). The full lists are in
[`../data/`](../data/).

### Core set by methodological category (60 studies)

| Category | Count |
|---|:---:|
| Classical PINN & Foundations | 12 |
| Optimization & Training | 10 |
| Domain Decomposition | 8 |
| Spectral & Multiscale | 8 |
| Neural Operators | 8 |
| Weak/Variational Forms | 6 |
| Sampling Strategies | 5 |
| Benchmarks & Evaluation | 3 |
| **Total** | **60** |

Browse or filter the core set directly:
[`../data/prisma_core_studies.csv`](../data/prisma_core_studies.csv) (columns:
`category, bibtex_key, year, title, venue`).

## Repository map

```
.
├── README.md                     # landing page
├── docs/                         # this guided documentation
│   ├── taxonomy.md
│   ├── pde-complexity-matrix.md
│   ├── method-families.md
│   ├── training-pathologies.md
│   ├── benchmark-findings.md
│   └── reading-guide.md
├── data/                         # PRISMA datasets + scoring rubric (+ data/README.md)
└── benchmark/                    # equal-budget benchmark: code, config, results, figures
```
