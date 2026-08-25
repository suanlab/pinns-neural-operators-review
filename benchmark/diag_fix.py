"""Test two candidate fixes for the power-of-two artifact.

Fix 1 (no retrain): band-limit the eval-time output to the training band
        (spectral truncation at k <= 32 = train Nyquist).
Fix 2 (retrain):    domain padding in FNO2d.forward (standard for
        non-periodic inputs, as in the official FNO Darcy code).
"""
import numpy as np
import torch
import torch.nn.functional as Fn

import benchmark_suite as bs
from benchmark_suite import DEVICE, FNO2d, rel_l2
from experiments import (darcy_fields_param, darcy_solutions, fno_inputs,
                         train_fno_darcy)

torch.set_default_device(DEVICE)


def lowpass(u, kmax):
    f = torch.fft.rfft2(torch.tensor(u))
    s = u.shape[-1]
    ky = torch.abs(torch.fft.fftfreq(s, d=1.0 / s))
    kx = torch.arange(f.shape[-1])
    mask = (ky[:, None] <= kmax) & (kx[None, :] <= kmax)
    return torch.fft.irfft2(f * mask, s=u.shape[-2:]).cpu().numpy()


class PaddedFNO2d(FNO2d):
    """FNO with domain padding for non-periodic inputs (pad ~1/8, crop)."""

    def forward(self, x):
        s1, s2 = x.shape[-2], x.shape[-1]
        p1, p2 = s1 // 8, s2 // 8
        x = Fn.pad(x, (0, p2, 0, p1))
        y = super().forward(x)
        return y[..., :s1, :s2]


def train_padded(A_tr, U_tr, s, epochs, batch, lr, seed):
    torch.manual_seed(seed)
    model = PaddedFNO2d(3, width=24, m1=12, m2=12)
    scale = float(U_tr.std())
    X = torch.tensor(fno_inputs(A_tr, s))
    Y = torch.tensor(U_tr[:, None] / scale)
    n = A_tr.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    nb = max(1, n // batch)
    for _ in range(epochs):
        for _ in range(nb):
            opt.zero_grad()
            il = torch.randint(0, n, (min(batch, n),))
            ((model(X[il]) - Y[il]) ** 2).mean().backward()
            opt.step()
    return model, scale


A_tr = darcy_fields_param(120, 64, seed=0)
U_tr = darcy_solutions(A_tr)

print("=== baseline (unpadded) FNO @64 ===")
m0, sc0 = train_fno_darcy(A_tr, U_tr, 64, 300, 20, 1e-3, pino=False, seed=0)
tests = {}
for s in [64, 96, 128, 192, 256]:
    A = darcy_fields_param(40, s, seed=9000 + s)
    tests[s] = (A, darcy_solutions(A))
for s in [64, 96, 128, 192, 256]:
    A, U = tests[s]
    with torch.no_grad():
        P = m0(torch.tensor(fno_inputs(A, s))).cpu().numpy()[:, 0] * sc0
    e_raw = rel_l2(P, U)
    e_lp = rel_l2(lowpass(P, 32), U) if s > 64 else e_raw
    print(f"  s={s:3d}: raw={e_raw:.3e}   lowpass(k<=32)={e_lp:.3e}")

print("\n=== Fix 2: domain-padded FNO @64 (retrained) ===")
m1, sc1 = train_padded(A_tr, U_tr, 64, 300, 20, 1e-3, seed=0)
for s in [64, 96, 128, 192, 256]:
    A, U = tests[s]
    with torch.no_grad():
        P = m1(torch.tensor(fno_inputs(A, s))).cpu().numpy()[:, 0] * sc1
    print(f"  s={s:3d}: padded={rel_l2(P, U):.3e}")
