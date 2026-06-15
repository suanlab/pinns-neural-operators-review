# Data

Datasets underlying the review's evidence synthesis and the PDE Complexity Matrix.

## `prisma_core_studies.csv` — Supplementary Table S1

The 60-study **PRISMA-screened methodological core set**: the primary literature
analyzed in the structured synthesis (545 records → 60 after screening).

| Column | Description |
|---|---|
| `category` | One of 8 methodological categories (primary assignment) |
| `bibtex_key` | Citation key matching the paper's bibliography |
| `year` | Publication year |
| `title` | Paper title |
| `venue` | Journal / conference |

Category counts: Classical PINN & Foundations (12), Optimization & Training (10),
Domain Decomposition (8), Spectral & Multiscale (8), Neural Operators (8),
Weak/Variational Forms (6), Sampling Strategies (5), Benchmarks & Evaluation (3).

## `extended_synthesis_corpus.csv` — Supplementary Table S2

The 155-paper **contextual corpus** (2018–2025) used for broader synthesis
statements — benchmarks, application comparisons, and adjacent operator-learning
work that extends beyond the screened core.

| Column | Description |
|---|---|
| `bibtex_key` | Citation key |
| `year` | Publication year |
| `title` | Paper title |
| `venue` | Journal / conference (may be blank for preprints) |

## `complexity_scoring_table.csv` — Supplementary Table S3

The reproducible 1–5 scoring rubric for the
[PDE Complexity Matrix](../docs/pde-complexity-matrix.md).

| Column | Description |
|---|---|
| `score` | Integer 1–5 |
| `nonlinearity_coupling` | Descriptor for the nonlinearity/coupling axis |
| `multiscale_spectral` | Descriptor for the multiscale/spectral axis |

### Quick start

```python
import pandas as pd
core = pd.read_csv("prisma_core_studies.csv")
print(core["category"].value_counts())
print(core[core.year >= 2023][["bibtex_key", "title"]])
```
