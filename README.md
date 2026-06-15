# Physics-Informed Neural Networks and Neural Operators for PDEs

### A Review of Architectures, Training Pathologies, and Method Selection

Companion repository for the review article submitted to *Neural Networks*
(Elsevier). It is meant to be **read alongside the paper** — a guided, browsable
companion rather than a bare file drop. You can explore the taxonomy, the PDE
Complexity Matrix, the method families, the training-pathology map, and a
reproducible benchmark, all cross-linked.

> Kim, N., Toshpulatov, M., & Lee, S. *Physics-Informed Neural Networks and
> Neural Operators for PDEs: A Review of Architectures, Training Pathologies, and
> Method Selection.* (Under review, *Neural Networks*.) See
> [`CITATION.cff`](CITATION.cff).

---

## What the review is about

PINNs and neural operators are usually contrasted on a single "PINNs vs.
operators" axis. This review argues that two **orthogonal** axes are needed, and
builds everything else on top of that distinction:

- **Representation level** — solution-level (approximate $u$ for one instance) vs.
  operator-level (learn $\mathcal{G}: a\mapsto u$ across a family).
- **Training paradigm** — physics-informed (supervision from the PDE) vs.
  data-driven (supervision from data).

|  | Solution-level | Operator-level |
|---|---|---|
| **Physics-informed** | Q-I: PINN, XPINN, VPINN, FBPINN, Deep Ritz, DGM | Q-II: PINO, PI-DeepONet |
| **Data-driven** | Q-III: data-fit surrogates | Q-IV: FNO, DeepONet, GNO, Transolver |

From there the review (i) relates training pathologies to PDE properties via a
**PDE Complexity Matrix**, (ii) synthesizes a 60-study PRISMA core set plus a
155-paper contextual corpus, and (iii) backs its method-selection guidance with a
small **equal-budget benchmark**.

## Start here

| If you want to… | Go to |
|---|---|
| Understand the framework | [docs/taxonomy.md](docs/taxonomy.md) |
| Pick a method for your PDE | [docs/pde-complexity-matrix.md](docs/pde-complexity-matrix.md) |
| Look up a specific method | [docs/method-families.md](docs/method-families.md) |
| Understand why training fails | [docs/training-pathologies.md](docs/training-pathologies.md) |
| See the benchmark results | [docs/benchmark-findings.md](docs/benchmark-findings.md) |
| Navigate the paper + literature | [docs/reading-guide.md](docs/reading-guide.md) |

## One figure

Equal-budget accuracy of representative methods from each quadrant on three
canonical PDEs (3 seeds; red line = complete failure):

![Accuracy by method](benchmark/figures/accuracy_by_method.png)

The headline lesson — *no method dominates; the right choice tracks PDE
complexity, data availability, and whether you need many-query reuse* — is what
the [taxonomy](docs/taxonomy.md) and
[complexity matrix](docs/pde-complexity-matrix.md) operationalize. Full discussion
in [docs/benchmark-findings.md](docs/benchmark-findings.md).

## Repository structure

```
.
├── README.md                 # this page
├── CITATION.cff              # how to cite
├── requirements.txt          # numpy, scipy, torch (benchmark); + matplotlib, pandas for figures
├── docs/                     # guided, cross-linked companion documentation
│   ├── taxonomy.md
│   ├── pde-complexity-matrix.md
│   ├── method-families.md
│   ├── training-pathologies.md
│   ├── benchmark-findings.md
│   └── reading-guide.md
├── data/                     # evidence base + scoring rubric
│   ├── prisma_core_studies.csv          # S1: 60-study core set
│   ├── extended_synthesis_corpus.csv    # S2: 155-paper contextual corpus
│   ├── complexity_scoring_table.csv     # S3: PDE Complexity Matrix rubric
│   └── README.md
└── benchmark/                # reproducible equal-budget benchmark
    ├── benchmark_suite.py
    ├── make_figures.py
    ├── benchmark_config.json
    ├── benchmark_results.csv
    ├── figures/
    └── README.md
```

The flat Supplementary files used in the journal submission (S1–S3, File S1) map
to `data/` and `benchmark/` here.

## Reproduce the benchmark

```bash
pip install -r requirements.txt
cd benchmark
python benchmark_suite.py --smoke    # ~1 min pipeline check
python benchmark_suite.py            # full run (~50 min on RTX 3060; CPU works too)
python make_figures.py               # regenerate figures
```

## License

Code and documentation in this repository are released under the
[MIT License](LICENSE). Please cite the article if you use them.
