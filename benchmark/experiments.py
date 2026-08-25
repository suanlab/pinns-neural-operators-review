"""Extended experiments for the review's proof-of-concept benchmark.

Four controlled comparative studies that substantiate claims which the paper
otherwise draws only from the cited literature, and that respond directly to
reviewer questions about operator generalization:

  E1. Resolution transfer (zero-shot super-resolution) - train a Darcy operator
      at one grid resolution, evaluate at finer grids.
  E2. Out-of-distribution generalization - train on one Darcy coefficient
      distribution, test on shifted distributions (correlation length, contrast).
  E3. Data-efficiency curves - relative L2 vs. number of labelled samples for a
      pure FNO and for PINO (physics residual).
  E4. Spectral-bias sweep - relative L2 vs. solution frequency for a plain PINN
      vs. a Fourier-feature PINN on a Helmholtz manufactured solution.

Reuses model and PDE building blocks from ``benchmark_suite.py``.

Usage:
    python experiments.py            # full run (GPU recommended)
    python experiments.py --smoke    # quick pipeline check

Outputs CSVs in this folder: exp1_resolution.csv, exp2_ood.csv,
exp3_data_efficiency.csv, exp4_spectral_bias.csv.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch

import benchmark_suite as bs
from benchmark_suite import (DEVICE, FNO2d, MLP, count_params, darcy_residual,
                             darcy_solve, gaussian_blur, grad, rel_l2)

SEEDS = (0, 1, 2)


# ---------------------------------------------------------------------------
# Darcy data with controllable distribution and resolution.
# ---------------------------------------------------------------------------
def darcy_fields_param(n, s, seed, sigma_ratio=12.0, contrast=1.0):
    """Log-normal coefficient fields. Larger sigma_ratio -> longer correlation
    length (smoother); larger contrast -> larger permeability variation."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        z = gaussian_blur(rng.standard_normal((s, s)), sigma=s / sigma_ratio)
        z = z / (z.std() + 1e-9)
        out.append(np.exp(contrast * z).astype(np.float32))
    return np.stack(out)


def darcy_solutions(A):
    return np.stack([darcy_solve(a) for a in A]).astype(np.float32)


def fno_inputs(A, s):
    gx = np.linspace(0, 1, s).astype(np.float32)
    Xg, Yg = np.meshgrid(gx, gx, indexing="ij")
    B = A.shape[0]
    return np.stack([A,
                     np.broadcast_to(Xg, (B, s, s)),
                     np.broadcast_to(Yg, (B, s, s))], 1).astype(np.float32)


def train_fno_darcy(A_tr, U_tr, s, epochs, batch, lr, pino=False, seed=0):
    """Train an FNO (optionally PINO) on Darcy. Returns (model, scale)."""
    torch.manual_seed(seed)
    model = FNO2d(3, width=24, m1=12, m2=12)
    scale = float(U_tr.std())
    X = torch.tensor(fno_inputs(A_tr, s))
    Y = torch.tensor(U_tr[:, None] / scale)
    a_all = torch.tensor(A_tr[:, None])
    h = 1.0 / (s - 1)
    n = A_tr.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    nb = max(1, n // batch)
    for _ in range(epochs):
        for _ in range(nb):
            opt.zero_grad()
            il = torch.randint(0, n, (min(batch, n),))
            loss = ((model(X[il]) - Y[il]) ** 2).mean()
            if pino:
                ia = torch.randint(0, n, (min(batch, n),))
                out = model(X[ia]) * scale
                r = darcy_residual(out, a_all[ia], h)
                bcl = (out[:, :, 0] ** 2).mean() + (out[:, :, -1] ** 2).mean() \
                    + (out[:, :, :, 0] ** 2).mean() + (out[:, :, :, -1] ** 2).mean()
                loss = loss + 1e-3 * (r ** 2).mean() + 10 * bcl / scale ** 2
            loss.backward()
            opt.step()
    return model, scale


def eval_fno(model, scale, A_te, U_te, s):
    with torch.no_grad():
        pred = model(torch.tensor(fno_inputs(A_te, s))).cpu().numpy()[:, 0] * scale
    return rel_l2(pred, U_te)


# ---------------------------------------------------------------------------
# E1. Resolution transfer (zero-shot super-resolution).
# ---------------------------------------------------------------------------
def exp1_resolution(cfg):
    s_train = 64
    eval_res = cfg["res_list"]
    rows = []
    # Pre-generate test sets at each resolution (fixed across seeds for fairness).
    test_sets = {}
    for s in eval_res:
        A = darcy_fields_param(cfg["n_test"], s, seed=9000 + s)
        test_sets[s] = (A, darcy_solutions(A))
    for pino in (False, True):
        method = "PINO" if pino else "FNO"
        per_res = {s: [] for s in eval_res}
        for sd in SEEDS:
            A_tr = darcy_fields_param(cfg["n_train"], s_train, seed=sd)
            U_tr = darcy_solutions(A_tr)
            model, scale = train_fno_darcy(A_tr, U_tr, s_train, cfg["epochs"],
                                           cfg["batch"], cfg["lr"], pino=pino,
                                           seed=sd)
            for s in eval_res:
                A_te, U_te = test_sets[s]
                per_res[s].append(eval_fno(model, scale, A_te, U_te, s))
        for s in eval_res:
            e = np.array(per_res[s])
            rows.append((method, s, s == s_train, e.mean(), e.std()))
            print(f"  E1 {method:5s} eval@{s:3d} "
                  f"({'train' if s==s_train else 'transfer'}): "
                  f"{e.mean():.3e} +/- {e.std():.1e}")
    _write("exp1_resolution.csv",
           ["method", "eval_resolution", "is_train_res", "rel_l2_mean",
            "rel_l2_std"], rows)


# ---------------------------------------------------------------------------
# E2. Out-of-distribution generalization.
# ---------------------------------------------------------------------------
def exp2_ood(cfg):
    s = 64
    # Training distribution: sigma_ratio=12, contrast=1 (matches main benchmark).
    shifts = [
        ("in-distribution", 12.0, 1.0),
        ("rougher (corr/2)", 24.0, 1.0),
        ("smoother (corr*2)", 6.0, 1.0),
        ("high-contrast (x2)", 12.0, 2.0),
    ]
    test_sets = {name: None for name, _, _ in shifts}
    for name, sr, ct in shifts:
        A = darcy_fields_param(cfg["n_test"], s, seed=7000, sigma_ratio=sr,
                               contrast=ct)
        test_sets[name] = (A, darcy_solutions(A))
    rows = []
    for kind in ("FNO", "PINO"):
        pino = kind == "PINO"
        per = {name: [] for name, _, _ in shifts}
        for sd in SEEDS:
            A_tr = darcy_fields_param(cfg["n_train"], s, seed=sd,
                                      sigma_ratio=12.0, contrast=1.0)
            U_tr = darcy_solutions(A_tr)
            model, scale = train_fno_darcy(A_tr, U_tr, s, cfg["epochs"],
                                           cfg["batch"], cfg["lr"], pino=pino,
                                           seed=sd)
            for name, _, _ in shifts:
                A_te, U_te = test_sets[name]
                per[name].append(eval_fno(model, scale, A_te, U_te, s))
        for name, _, _ in shifts:
            e = np.array(per[name])
            rows.append((kind, name, e.mean(), e.std()))
            print(f"  E2 {kind:5s} {name:22s}: {e.mean():.3e} +/- {e.std():.1e}")
    _write("exp2_ood.csv",
           ["method", "test_distribution", "rel_l2_mean", "rel_l2_std"], rows)


# ---------------------------------------------------------------------------
# E3. Data-efficiency curves.
# ---------------------------------------------------------------------------
def exp3_data_efficiency(cfg):
    s = 64
    n_pool = max(cfg["n_list"])
    A_te = darcy_fields_param(cfg["n_test"], s, seed=6000)
    U_te = darcy_solutions(A_te)
    rows = []
    for kind in ("FNO", "PINO"):
        pino = kind == "PINO"
        for n in cfg["n_list"]:
            errs = []
            for sd in SEEDS:
                A_tr = darcy_fields_param(n, s, seed=100 + sd)
                U_tr = darcy_solutions(A_tr)
                model, scale = train_fno_darcy(A_tr, U_tr, s, cfg["epochs"],
                                               cfg["batch"], cfg["lr"],
                                               pino=pino, seed=sd)
                errs.append(eval_fno(model, scale, A_te, U_te, s))
            e = np.array(errs)
            rows.append((kind, n, e.mean(), e.std()))
            print(f"  E3 {kind:5s} n={n:4d}: {e.mean():.3e} +/- {e.std():.1e}")
    _write("exp3_data_efficiency.csv",
           ["method", "n_labeled", "rel_l2_mean", "rel_l2_std"], rows)


# ---------------------------------------------------------------------------
# E4. Spectral-bias sweep (Helmholtz manufactured solution sin(a pi x) sin(a pi y)).
# ---------------------------------------------------------------------------
def helm_train_freq(a, variant, iters, colloc, bc_n, lr, seed):
    """Self-contained Helmholtz PINN trainer parameterized by frequency a."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    k = 1.0

    def exact(X, Y):
        return np.sin(a * np.pi * X) * np.sin(a * np.pi * Y)

    def fsrc(X, Y):
        return (-(2 * (a * np.pi) ** 2) + k ** 2) * exact(X, Y)

    pts = rng.uniform(-1, 1, (colloc, 2))
    xy = torch.tensor(pts, dtype=torch.float32).requires_grad_(True)
    f_c = torch.tensor(fsrc(pts[:, 0], pts[:, 1]), dtype=torch.float32)[:, None]
    bc = rng.uniform(-1, 1, (bc_n, 2))
    side = rng.integers(0, 4, bc_n)
    bc[side == 0, 0] = -1; bc[side == 1, 0] = 1
    bc[side == 2, 1] = -1; bc[side == 3, 1] = 1
    bc_t = torch.tensor(bc, dtype=torch.float32)

    if variant == "ff":
        freqs = torch.tensor(
            np.concatenate([np.eye(2) * f for f in
                            [np.pi, 2 * np.pi, 4 * np.pi, 6 * np.pi, 8 * np.pi]],
                           axis=1), dtype=torch.float32)
        model = MLP(2, 1, fourier_B=freqs)
    else:
        model = MLP(2, 1)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for _ in range(iters):
        opt.zero_grad()
        u = model(xy)
        g = grad(u, xy)
        u_xx = grad(g[:, :1], xy)[:, :1]
        u_yy = grad(g[:, 1:], xy)[:, 1:]
        res = u_xx + u_yy + k ** 2 * u - f_c
        loss = (res ** 2).mean() / 1000.0 + 100 * (model(bc_t) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()

    gx = np.linspace(-1, 1, 128)
    X, Y = np.meshgrid(gx, gx, indexing="ij")
    zin = torch.tensor(np.stack([X.ravel(), Y.ravel()], -1), dtype=torch.float32)
    with torch.no_grad():
        pred = model(zin).cpu().numpy().reshape(128, 128)
    return rel_l2(pred, exact(X, Y))


def exp4_spectral_bias(cfg):
    rows = []
    for variant, label in (("pinn", "PINN"), ("ff", "FF-PINN")):
        for a in cfg["a_list"]:
            errs = [helm_train_freq(a, variant, cfg["iters"], cfg["colloc"],
                                    cfg["bc_n"], cfg["lr"], sd) for sd in SEEDS]
            e = np.array(errs)
            rows.append((label, a, e.mean(), e.std()))
            print(f"  E4 {label:8s} a={a:2d}: {e.mean():.3e} +/- {e.std():.1e}")
    _write("exp4_spectral_bias.csv",
           ["method", "frequency_a", "rel_l2_mean", "rel_l2_std"], rows)


def _write(name, header, rows):
    with open(name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.4e}" if isinstance(x, float) else x for x in r])
    print("  wrote", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="e1,e2,e3,e4",
                    help="comma list of experiments to run, e.g. e1,e3")
    args = ap.parse_args()
    only = set(args.only.lower().split(","))
    torch.set_default_device(DEVICE)
    print(f"device={DEVICE}, smoke={args.smoke}")

    if args.smoke:
        op = dict(n_train=24, n_test=8, epochs=8, batch=10, lr=1e-3)
        cfg1 = {**op, "res_list": [64, 96]}
        cfg2 = {**op}
        cfg3 = {**op, "n_list": [12, 24]}
        cfg4 = dict(a_list=[2, 4], iters=150, colloc=1024, bc_n=128, lr=1e-3)
    else:
        op = dict(n_train=120, n_test=40, epochs=300, batch=20, lr=1e-3)
        # Full sweep including exact power-of-two multiples (128, 256). The
        # earlier near-Nyquist artifact at those resolutions was traced to the
        # missing non-periodic domain padding and is fixed in FNO2d (see
        # diag_nyquist.py / diag_fix.py).
        cfg1 = {**op, "res_list": [48, 64, 96, 128, 192, 256]}
        cfg2 = {**op}
        cfg3 = {**op, "n_list": [15, 30, 60, 120, 240]}
        cfg4 = dict(a_list=[2, 4, 6, 8, 10], iters=8000, colloc=4096,
                    bc_n=512, lr=1e-3)

    t0 = time.perf_counter()
    if "e1" in only:
        print("\n=== E1: Resolution transfer (Darcy, train@64) ===")
        exp1_resolution(cfg1)
    if "e2" in only:
        print("\n=== E2: Out-of-distribution generalization (Darcy) ===")
        exp2_ood(cfg2)
    if "e3" in only:
        print("\n=== E3: Data-efficiency (Darcy) ===")
        exp3_data_efficiency(cfg3)
    if "e4" in only:
        print("\n=== E4: Spectral-bias sweep (Helmholtz) ===")
        exp4_spectral_bias(cfg4)
    print(f"\nTotal wall time {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
