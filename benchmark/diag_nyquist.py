"""Diagnose the power-of-two resolution artifact in E1 (AE-2/R9-2).

Trains one FNO at 64^2, then discriminates between hypotheses:
  A) reproduce: error at 96/128/160/256 with the original test seeds
  B) test-set draw: error at 128/256 with different seeds
  C) per-sample distribution at 128: uniform inflation vs. few outliers
  D) spectral signature: where does the prediction error live in frequency?
"""
import numpy as np
import torch

import benchmark_suite as bs
from benchmark_suite import DEVICE, rel_l2
from experiments import (darcy_fields_param, darcy_solutions, eval_fno,
                         fno_inputs, train_fno_darcy)

torch.set_default_device(DEVICE)

A_tr = darcy_fields_param(120, 64, seed=0)
U_tr = darcy_solutions(A_tr)
model, scale = train_fno_darcy(A_tr, U_tr, 64, 300, 20, 1e-3, pino=False,
                               seed=0)
print("trained FNO @64")

print("\n[A] reproduce with original seeds (9000+s):")
for s in [96, 128, 160, 256]:
    A = darcy_fields_param(40, s, seed=9000 + s)
    U = darcy_solutions(A)
    print(f"  s={s:3d} seed={9000+s}: relL2={eval_fno(model, scale, A, U, s):.3e}")

print("\n[B] different test-set seeds at 128 and 256:")
for s in [128, 256]:
    for sd in [1111, 2222, 3333]:
        A = darcy_fields_param(40, s, seed=sd)
        U = darcy_solutions(A)
        print(f"  s={s:3d} seed={sd}: relL2={eval_fno(model, scale, A, U, s):.3e}")

print("\n[C] per-sample errors at s=128 seed=9128:")
A = darcy_fields_param(40, 128, seed=9128)
U = darcy_solutions(A)
with torch.no_grad():
    P = model(torch.tensor(fno_inputs(A, 128))).cpu().numpy()[:, 0] * scale
errs = [rel_l2(P[i], U[i]) for i in range(40)]
errs = np.array(errs)
print(f"  mean={errs.mean():.3e} median={np.median(errs):.3e} "
      f"max={errs.max():.3e} min={errs.min():.3e}")
print("  worst 5:", np.sort(errs)[-5:].round(3))

print("\n[D] spectral signature of error, worst sample:")
i = int(np.argmax(errs))
E = P[i] - U[i]
F = np.abs(np.fft.rfft2(E))
tot = F.sum()
lo = F[:13, :13].sum() + F[-12:, :13].sum()      # inside learned modes
print(f"  low-mode (|k|<12) error energy fraction: {lo/tot:.3f}")
ny_row = F[64, :].sum()                            # ky = 64 (Nyquist of 128)
ny_col = F[:, 64].sum()                            # kx = 64
print(f"  Nyquist row/col fraction: {(ny_row+ny_col)/tot:.4f}")
# radial profile coarse bands
ky = np.fft.fftfreq(128, d=1/128)[:, None]
kx = np.arange(65)[None, :]
r = np.sqrt(ky**2 + kx**2)
for lohi in [(0, 12), (12, 24), (24, 48), (48, 65)]:
    m = (r >= lohi[0]) & (r < lohi[1])
    print(f"  band {lohi}: {F[m].sum()/tot:.3f}")
print("\n  reference field spectrum (same bands), U[i]:")
FU = np.abs(np.fft.rfft2(U[i]))
for lohi in [(0, 12), (12, 24), (24, 48), (48, 65)]:
    m = (r >= lohi[0]) & (r < lohi[1])
    print(f"  band {lohi}: {FU[m].sum()/FU.sum():.3f}")
