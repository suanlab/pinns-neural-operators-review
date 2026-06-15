"""Generate figures from the proof-of-concept benchmark results.

Reads ``benchmark_results.csv`` (produced by ``benchmark_suite.py``) and writes
three figures to ``figures/``:

1. ``accuracy_by_method.png``      - relative L2 error per method, grouped by PDE.
2. ``accuracy_vs_cost.png``        - accuracy/training-cost trade-off.
3. ``pino_data_efficiency.png``    - regime-dependent value of physics residuals.

Usage:
    python make_figures.py

Dependencies: pandas, matplotlib (CPU only). Run from the ``benchmark/`` folder.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(HERE, "benchmark_results.csv"))
PDES = ["Burgers", "Darcy", "Helmholtz"]

# Colour by method family for visual grouping.
FAMILY = {
    "Classical FD": "classical",
    "PINN": "solution",
    "FF-PINN": "solution",
    "FBPINN-lite": "solution",
    "FNO (120 lab.)": "operator",
    "FNO (30 lab.)": "operator",
    "DeepONet (120 lab.)": "operator",
    "PINO (30 lab.+res)": "hybrid",
}
FAMILY_COLOR = {
    "classical": "#444444",
    "solution": "#1f77b4",
    "operator": "#ff7f0e",
    "hybrid": "#2ca02c",
}


def family(method: str) -> str:
    return FAMILY.get(method, "solution")


# ---------------------------------------------------------------------------
# Figure 1: relative L2 error per method, grouped by PDE (log scale).
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, pde in zip(axes, PDES):
    sub = df[df["problem"] == pde].reset_index(drop=True)
    colors = [FAMILY_COLOR[family(m)] for m in sub["method"]]
    bars = ax.bar(range(len(sub)), sub["rel_l2_mean"], color=colors,
                  yerr=sub["rel_l2_std"], capsize=3)
    ax.set_yscale("log")
    ax.set_title(f"{pde}", fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub["method"], rotation=55, ha="right", fontsize=8)
    ax.axhline(1.0, color="red", ls="--", lw=0.8, alpha=0.6)
    ax.grid(axis="y", ls=":", alpha=0.4)
axes[0].set_ylabel("Relative $L^2$ error (log scale)", fontsize=11)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
fig.legend(handles, ["Classical solver", "Solution-level (PINN)",
                     "Operator-level", "Hybrid (PINO)"],
           loc="upper center", ncol=4, fontsize=10, frameon=False,
           bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Equal-budget accuracy across taxonomy quadrants (3 seeds, mean $\\pm$ std)",
             y=1.07, fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "accuracy_by_method.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: accuracy vs training cost trade-off.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
markers = {"Burgers": "o", "Darcy": "s", "Helmholtz": "^"}
for pde in PDES:
    sub = df[df["problem"] == pde]
    for _, row in sub.iterrows():
        # classical solver has ~0 training time; place at a small floor for log axis.
        t = row["train_s"] if row["train_s"] > 0 else 0.05
        ax.scatter(t, row["rel_l2_mean"], s=90, marker=markers[pde],
                   color=FAMILY_COLOR[family(row["method"])],
                   edgecolor="k", linewidth=0.4, alpha=0.85)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Training time (s, log scale)  -  classical solver placed at floor", fontsize=11)
ax.set_ylabel("Relative $L^2$ error (log scale)", fontsize=11)
ax.set_title("Accuracy vs. training cost: cheaper-and-lower-left is better",
             fontsize=12, fontweight="bold")
ax.grid(ls=":", alpha=0.4)
fam_handles = [plt.Line2D([0], [0], marker="o", ls="", color=c, mec="k",
                          label=l) for l, c in
               zip(["Classical solver", "Solution-level (PINN)",
                    "Operator-level", "Hybrid (PINO)"], FAMILY_COLOR.values())]
shape_handles = [plt.Line2D([0], [0], marker=m, ls="", color="gray",
                            mec="k", label=p) for p, m in markers.items()]
leg1 = ax.legend(handles=fam_handles, loc="lower left", fontsize=9,
                 title="Method family")
ax.add_artist(leg1)
ax.legend(handles=shape_handles, loc="upper right", fontsize=9, title="PDE")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "accuracy_vs_cost.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: regime-dependent value of physics residuals (PINO).
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.5))
groups = ["FNO (120 lab.)", "FNO (30 lab.)", "PINO (30 lab.+res)"]
labels = ["FNO\n(120 labels)", "FNO\n(30 labels)", "PINO\n(30 labels + residual)"]
x = np.arange(len(groups))
width = 0.35
for i, pde in enumerate(["Burgers", "Darcy"]):
    sub = df[df["problem"] == pde].set_index("method")
    vals = [sub.loc[g, "rel_l2_mean"] for g in groups]
    errs = [sub.loc[g, "rel_l2_std"] for g in groups]
    ax.bar(x + (i - 0.5) * width, vals, width, yerr=errs, capsize=4,
           label=pde, color=["#8c6bb1", "#41ae76"][i])
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("Relative $L^2$ error (log scale)", fontsize=11)
ax.set_title("When do PDE residuals help an operator?\n"
             "Synergy on Darcy (accurate residual) vs. liability on Burgers "
             "(shock-corrupted residual)", fontsize=11, fontweight="bold")
ax.legend(title="PDE", fontsize=10)
ax.grid(axis="y", ls=":", alpha=0.4)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "pino_data_efficiency.png"), dpi=150,
            bbox_inches="tight")
plt.close(fig)

print("Wrote 3 figures to", FIG_DIR)
for f in sorted(os.listdir(FIG_DIR)):
    print("  -", f)
