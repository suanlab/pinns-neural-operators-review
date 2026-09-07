"""Generate figures for the extended experiments (experiments.py outputs).

Reads exp1_resolution.csv, exp2_ood.csv, exp3_data_efficiency.csv,
exp4_spectral_bias.csv and writes four figures to figures/.

Usage:
    python make_experiment_figures.py

Dependencies: pandas, matplotlib. Run from the benchmark/ folder.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

C = {"FNO": "#ff7f0e", "PINO": "#2ca02c", "PINN": "#1f77b4", "FF-PINN": "#d62728"}


matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3


def save(fig, name):
    """Write a raster copy (for the repo docs) and a vector PDF (for the journal)."""
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=150, bbox_inches="tight")
    pdf_name = os.path.splitext(name)[0] + ".pdf"
    fig.savefig(os.path.join(FIG, pdf_name), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name, "and", pdf_name)


# E1 - resolution transfer
def fig_e1():
    df = pd.read_csv(os.path.join(HERE, "exp1_resolution.csv"))
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in ["FNO", "PINO"]:
        s = df[df.method == m].sort_values("eval_resolution")
        ax.errorbar(s.eval_resolution, s.rel_l2_mean, yerr=s.rel_l2_std,
                    marker="o", capsize=3, color=C[m], label=m)
    tr = df[df.is_train_res == True].eval_resolution.iloc[0]  # noqa: E712
    ax.axvline(tr, color="gray", ls="--", lw=0.9, alpha=0.7)
    ax.text(tr, ax.get_ylim()[1], " training resolution", va="top",
            fontsize=9, color="gray")
    ax.set_xlabel("Evaluation grid resolution (per side)", fontsize=11)
    ax.set_ylabel("Relative $L^2$ error", fontsize=11)
    ax.set_title("E1. Zero-shot resolution transfer (Darcy, trained at 64$^2$)",
                 fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(ls=":", alpha=0.4)
    save(fig, "exp_resolution_transfer.png")


# E2 - OOD
def fig_e2():
    df = pd.read_csv(os.path.join(HERE, "exp2_ood.csv"))
    order = ["in-distribution", "rougher (corr/2)", "smoother (corr*2)",
             "high-contrast (x2)"]
    df = df[df.test_distribution.isin(order)]
    import numpy as np
    x = np.arange(len(order)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, m in enumerate(["FNO", "PINO"]):
        s = df[df.method == m].set_index("test_distribution").loc[order]
        ax.bar(x + (i - 0.5) * w, s.rel_l2_mean, w, yerr=s.rel_l2_std,
               capsize=4, color=C[m], label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=9)
    ax.set_ylabel("Relative $L^2$ error", fontsize=11)
    ax.set_title("E2. Out-of-distribution generalization (Darcy)\n"
                 "trained on in-distribution fields only",
                 fontsize=12, fontweight="bold")
    ax.legend(title="Method"); ax.grid(axis="y", ls=":", alpha=0.4)
    save(fig, "exp_ood.png")


# E3 - data efficiency
def fig_e3():
    df = pd.read_csv(os.path.join(HERE, "exp3_data_efficiency.csv"))
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in ["FNO", "PINO"]:
        s = df[df.method == m].sort_values("n_labeled")
        ax.errorbar(s.n_labeled, s.rel_l2_mean, yerr=s.rel_l2_std,
                    marker="o", capsize=3, color=C[m], label=m)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Number of labeled training samples", fontsize=11)
    ax.set_ylabel("Relative $L^2$ error", fontsize=11)
    ax.set_title("E3. Data efficiency: physics residual vs. labeled data (Darcy)",
                 fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(which="both", ls=":", alpha=0.4)
    save(fig, "exp_data_efficiency.png")


# E4 - spectral bias
def fig_e4():
    df = pd.read_csv(os.path.join(HERE, "exp4_spectral_bias.csv"))
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in ["PINN", "FF-PINN"]:
        s = df[df.method == m].sort_values("frequency_a")
        ax.errorbar(s.frequency_a, s.rel_l2_mean, yerr=s.rel_l2_std,
                    marker="o", capsize=3, color=C[m], label=m)
    ax.axhline(1.0, color="red", ls="--", lw=0.8, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Solution frequency $a$  (manufactured $\\sin a\\pi x \\sin a\\pi y$)",
                  fontsize=11)
    ax.set_ylabel("Relative $L^2$ error (log scale)", fontsize=11)
    ax.set_title("E4. Spectral bias: plain PINN vs. Fourier-feature PINN (Helmholtz)",
                 fontsize=12, fontweight="bold")
    ax.legend(); ax.grid(which="both", ls=":", alpha=0.4)
    save(fig, "exp_spectral_bias.png")


def main():
    fig_e1(); fig_e2(); fig_e3(); fig_e4()
    print("Done.")


if __name__ == "__main__":
    main()
