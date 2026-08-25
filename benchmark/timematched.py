"""Wall-clock-matched benchmark protocol (AE-1/R9-1).

Re-runs every neural method under a COMMON wall-clock training budget:
  T_sol = 100 s for solution-level methods (PINN / FF-PINN / FBPINN-lite)
  T_op  =  25 s for operator methods (FNO / DeepONet / PINO)

Implementation: per-method iteration/epoch counts are scaled from the
measured throughput of the iteration-matched run (benchmark_results.csv on
the same GPU), then the UNCHANGED training functions from benchmark_suite
are called with a scaled Budget (dataclasses.replace). This keeps a single
code path for both protocols; the scheduler horizon follows the scaled
count automatically. Actual training times are re-measured and reported.

Usage: python timematched.py            (requires a fresh benchmark_results.csv)
"""

from __future__ import annotations

import csv
import dataclasses
import time

import numpy as np
import torch

import benchmark_suite as bs
from benchmark_suite import DEVICE, Budget, rel_l2

T_SOL = 100.0   # seconds, solution-level methods
T_OP = 25.0     # seconds, operator methods

torch.set_default_device(DEVICE)


def measured_times(path="benchmark_results.csv"):
    t = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            t[(r["problem"], r["method"])] = float(r["train_s"])
    return t


def scaled(budget, *, pinn_iters=None, op_epochs=None):
    kw = {}
    if pinn_iters is not None:
        kw["pinn_iters"] = max(50, int(round(pinn_iters)))
    if op_epochs is not None:
        kw["op_epochs"] = max(1, int(round(op_epochs)))
    return dataclasses.replace(budget, **kw)


ROWS = []


def record(problem, method, errs, ts, infs, res_evals, params, note):
    peak = 0.0
    if DEVICE.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
    e = np.array(errs)
    ROWS.append([problem, method, f"{e.mean():.4e}", f"{e.std():.1e}",
                 f"{np.mean(ts):.2f}", f"{np.mean(infs):.5f}",
                 f"{res_evals:.3e}", params, f"{peak:.0f}", note])
    print(f"[{problem:9s}] {method:14s} relL2={e.mean():.3e} (+/-{e.std():.1e})"
          f"  train={np.mean(ts):6.1f}s  {note}")


def main():
    tm = measured_times()
    budget = Budget()
    t_all = time.perf_counter()

    # ---------------- datasets (identical to benchmark_suite.main) ---------
    print("preparing datasets ...")
    bs.BURGERS_DATA = bs.burgers_dataset(budget)
    n_all = budget.n_train + budget.n_test
    A_fields = bs.darcy_fields(n_all, 64, seed=99)
    U_sols = np.stack([bs.darcy_solve(a) for a in A_fields])
    bs.DARCY_DATA = (A_fields, U_sols)
    a0_fine = bs.upsample_field(A_fields[0], 4 * 63 + 1)
    u_ref = bs.darcy_solve(a0_fine)[::4, ::4]

    # ---------------- Burgers ---------------------------------------------
    print(f"\n=== Burgers (T_sol={T_SOL:.0f}s, T_op={T_OP:.0f}s) ===")
    for label, fb in [("PINN", False), ("FBPINN-lite", True)]:
        it = 8000 * T_SOL / tm[("Burgers", label)]
        b = scaled(budget, pinn_iters=it)
        errs, ts, infs = [], [], []
        for sd in budget.seeds:
            e, t, i, re_, npar = bs.train_pinn_burgers(b, sd, fbpinn=fb)
            errs.append(e); ts.append(t); infs.append(i)
        record("Burgers", label, errs, ts, infs, re_, npar,
               f"{b.pinn_iters} iters @ T={T_SOL:.0f}s")

    for label, kind, nlab in [
            ("FNO (120 lab.)", "fno", budget.n_train),
            ("FNO (30 lab.)", "fno", budget.n_train_small),
            ("DeepONet (120 lab.)", "deeponet", budget.n_train),
            ("PINO (30 lab.+res)", "pino", budget.n_train_small)]:
        ep = 300 * T_OP / tm[("Burgers", label)]
        b = scaled(budget, op_epochs=ep)
        errs, ts, infs = [], [], []
        for sd in budget.seeds:
            e, t, i, re_, npar = bs.train_operator_burgers(b, sd, kind, nlab)
            errs.append(e); ts.append(t); infs.append(i)
        record("Burgers", label, errs, ts, infs, re_, npar,
               f"{b.op_epochs} epochs @ T={T_OP:.0f}s")

    # ---------------- Darcy -----------------------------------------------
    print("\n=== Darcy ===")
    it = 8000 * T_SOL / tm[("Darcy", "PINN")]
    b = scaled(budget, pinn_iters=it)
    errs, ts, infs = [], [], []
    for sd in budget.seeds:
        pred, t, i, re_, npar = bs.train_pinn_darcy(b, sd, A_fields[0])
        errs.append(rel_l2(pred, u_ref)); ts.append(t); infs.append(i)
    record("Darcy", "PINN", errs, ts, infs, re_, npar,
           f"{b.pinn_iters} iters @ T={T_SOL:.0f}s")

    for label, kind, nlab in [
            ("FNO (120 lab.)", "fno", budget.n_train),
            ("FNO (30 lab.)", "fno", budget.n_train_small),
            ("DeepONet (120 lab.)", "deeponet", budget.n_train),
            ("PINO (30 lab.+res)", "pino", budget.n_train_small)]:
        ep = 300 * T_OP / tm[("Darcy", label)]
        b = scaled(budget, op_epochs=ep)
        errs, ts, infs = [], [], []
        for sd in budget.seeds:
            e, t, i, re_, npar = bs.train_operator_darcy(b, sd, kind, nlab)
            errs.append(e); ts.append(t); infs.append(i)
        record("Darcy", label, errs, ts, infs, re_, npar,
               f"{b.op_epochs} epochs @ T={T_OP:.0f}s")

    # ---------------- Helmholtz -------------------------------------------
    print("\n=== Helmholtz ===")
    for label, var in [("PINN", "pinn"), ("FF-PINN", "ff"),
                       ("FBPINN-lite", "fbpinn")]:
        it = 8000 * T_SOL / tm[("Helmholtz", label)]
        b = scaled(budget, pinn_iters=it)
        errs, ts, infs = [], [], []
        for sd in budget.seeds:
            e, t, i, re_, npar = bs.train_pinn_helm(b, sd, variant=var)
            errs.append(e); ts.append(t); infs.append(i)
        record("Helmholtz", label, errs, ts, infs, re_, npar,
               f"{b.pinn_iters} iters @ T={T_SOL:.0f}s")

    with open("benchmark_results_timematched.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem", "method", "rel_l2_mean", "rel_l2_std",
                    "train_s", "infer_s", "residual_evals", "params",
                    "peak_mem_mb", "budget_note"])
        w.writerows(ROWS)
    print(f"\nwrote benchmark_results_timematched.csv; total "
          f"{(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
