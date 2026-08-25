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

## `error_band_anchors.csv` — Supplementary Table S4

Per-cell anchor mapping for the error-band synthesis table in the paper
(indicative relative-$L^2$ bands by PDE regime × method family). For each cell:
the decade band, the anchor studies (citation keys) whose published
relative-$L^2$ tables the band spans, and a basis note. Cells resting on a
single anchor (notably the PINO column) are flagged so readers can weight them
accordingly. Bands are decade ranges of published anchor values — no pooling,
medians, or confidence intervals.

| Column | Description |
|---|---|
| `regime` | PDE complexity regime (row of the paper table) |
| `method_family` | Method family (column of the paper table) |
| `band_rel_l2` | Decade band of relative $L^2$ error |
| `anchor_codes` | Short codes matching the paper table legend |
| `anchor_bibtex_keys` | Citation keys of the anchor studies |
| `basis_note` | What the anchors provide for this cell |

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
