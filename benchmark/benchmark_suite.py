"""Proof-of-concept unified benchmark for the survey
"Physics-Informed Neural Networks and Neural Operators for PDEs:
A Unified Taxonomy and Systematic Review" (Neural Networks, NEUNET-D-26-02732).

Compares representative methods from each taxonomy quadrant on three canonical
PDEs under a documented equal-budget protocol:

  Burgers 1D   (nu = 0.01/pi)   : classical FD, PINN, FBPINN-lite,
                                  FNO, DeepONet, PINO (full space-time field)
  Darcy 2D     (-div(a grad u)=1): classical FD, PINN (single instance),
                                  FNO, DeepONet, PINO (a -> u operator task)
  Helmholtz 2D (a1=a2=6, k=1)   : classical FD, PINN, Fourier-feature PINN,
                                  FBPINN-lite (solution-level stress test)

References: Burgers uses the exact Cole-Hopf solution evaluated by
Gauss-Hermite quadrature; Darcy uses a 4x-refined FD solution; Helmholtz uses
the analytic manufactured solution.

Metrics per method: relative L2 error, training time, inference time,
number of pointwise PDE-residual evaluations during training, parameter count.
Neural methods are repeated over 3 seeds (mean +/- std reported).

Usage:
  python benchmark_suite.py            # full run (CPU: ~1-2 h)
  python benchmark_suite.py --smoke    # quick correctness check (~2 min)

Dependencies: numpy, scipy, torch (CPU is sufficient).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------------
# Budget configuration (documented in the manuscript)
# ----------------------------------------------------------------------------


@dataclass
class Budget:
    pinn_iters: int = 8000          # Adam iterations, full-batch collocation
    pinn_colloc: int = 4096         # interior collocation points
    pinn_bc: int = 512              # boundary/initial points
    op_epochs: int = 300            # operator-model epochs
    op_batch: int = 20
    n_train: int = 120              # labelled samples for data-rich operators
    n_train_small: int = 30         # labelled samples for the scarce-data regime
    n_test: int = 30
    seeds: tuple = (0, 1, 2)
    lr: float = 1e-3


def smoke_budget() -> Budget:
    return Budget(pinn_iters=150, pinn_colloc=1024, pinn_bc=128,
                  op_epochs=8, op_batch=10, n_train=24, n_train_small=8,
                  n_test=6, seeds=(0,))


# ----------------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------------


@dataclass
class Result:
    problem: str
    method: str
    rel_l2_mean: float
    rel_l2_std: float
    train_s: float
    infer_s: float
    res_evals: float
    params: int
    peak_mem_mb: float = 0.0
    note: str = ""


RESULTS: list[Result] = []


def record(problem, method, errs, train_s, infer_s, res_evals, params, note=""):
    peak_mb = 0.0
    if DEVICE.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
    r = Result(problem, method, float(np.mean(errs)), float(np.std(errs)),
               float(np.mean(train_s)), float(np.mean(infer_s)),
               float(res_evals), int(params), peak_mb, note)
    RESULTS.append(r)
    print(f"[{problem:9s}] {method:14s} relL2={r.rel_l2_mean:.3e}"
          f" (+/-{r.rel_l2_std:.1e})  train={r.train_s:7.1f}s"
          f"  infer={r.infer_s*1e3:7.2f}ms  resEvals={r.res_evals:.2e}"
          f"  params={r.params}  peakMem={r.peak_mem_mb:.0f}MB")


def rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def timed_infer(fn, n=10):
    fn()  # warmup
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


# ============================================================================
# 1. BURGERS 1D  --  u_t + u u_x = nu u_xx, x in [-1,1], t in [0,1]
#    u0(x) = -(a sin(pi x) + b sin(2 pi x)), Dirichlet u(+-1,t)=0
#    Exact reference via Cole-Hopf + Gauss-Hermite quadrature.
# ============================================================================

NU = 0.01 / np.pi
GH_NODES, GH_WEIGHTS = np.polynomial.hermite.hermgauss(160)


def burgers_exact(a, b, xs, ts):
    """Cole-Hopf solution on grid (len(ts), len(xs)). t=0 entries use the IC."""
    def F(y):  # antiderivative of u0 from 0 to y
        return (a / np.pi) * (np.cos(np.pi * y) - 1.0) + \
               (b / (2 * np.pi)) * (np.cos(2 * np.pi * y) - 1.0)

    out = np.zeros((len(ts), len(xs)))
    for it, t in enumerate(ts):
        if t < 1e-8:
            out[it] = -(a * np.sin(np.pi * xs) + b * np.sin(2 * np.pi * xs))
            continue
        s = np.sqrt(4 * NU * t)
        y = xs[:, None] - s * GH_NODES[None, :]          # (nx, ngh)
        e = -F(y) / (2 * NU)                             # exponents
        e -= e.max(axis=1, keepdims=True)                # stabilise
        E = GH_WEIGHTS[None, :] * np.exp(e)
        num = (np.sqrt(4 * NU / t) * (E * GH_NODES[None, :]).sum(axis=1))
        out[it] = num / E.sum(axis=1)
    return out


def burgers_fd_solve(a, b, nx=512, ts=None):
    """Classical method-of-lines FD solver (first-order upwind convection,
    central diffusion, LSODA with banded Jacobian)."""
    from scipy.integrate import solve_ivp
    xs = np.linspace(-1, 1, nx)
    dx = xs[1] - xs[0]
    u0 = -(a * np.sin(np.pi * xs) + b * np.sin(2 * np.pi * xs))

    def rhs(t, u):
        du = np.zeros_like(u)
        fwd = (u[2:] - u[1:-1]) / dx
        bwd = (u[1:-1] - u[:-2]) / dx
        ux = np.where(u[1:-1] > 0, bwd, fwd)
        uxx = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        du[1:-1] = -u[1:-1] * ux + NU * uxx
        return du

    sol = solve_ivp(rhs, (0, 1), u0, t_eval=ts, method="LSODA",
                    rtol=1e-6, atol=1e-8, lband=1, uband=1)
    assert sol.success, f"Burgers FD solver failed: {sol.message}"
    return xs, sol.y.T  # (nt, nx)


class EnsembleMLP(nn.Module):
    """S parallel small MLPs evaluated via batched matmul (for FBPINN)."""

    def __init__(self, S, din, width=32, depth=2):
        super().__init__()
        dims = [din] + [width] * depth + [1]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            w = torch.empty(S, d_in, d_out)
            nn.init.xavier_uniform_(w)
            self.W.append(nn.Parameter(w))
            self.b.append(nn.Parameter(torch.zeros(S, 1, d_out)))

    def forward(self, x):  # x: (S, N, din) -> (S, N, 1)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = torch.bmm(x, W) + b
            if i < len(self.W) - 1:
                x = torch.tanh(x)
        return x


class MLP(nn.Module):
    def __init__(self, din, dout, width=64, depth=4, fourier_B=None):
        super().__init__()
        self.fourier_B = fourier_B  # (din, nfeat) tensor or None
        d0 = din if fourier_B is None else 2 * fourier_B.shape[1]
        layers, d = [], d0
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers += [nn.Linear(d, dout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if self.fourier_B is not None:
            proj = x @ self.fourier_B
            x = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(x)


def grad(outputs, inputs):
    return torch.autograd.grad(outputs, inputs,
                               grad_outputs=torch.ones_like(outputs),
                               create_graph=True)[0]


def train_pinn_burgers(budget: Budget, seed: int, fbpinn=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # collocation / IC / BC points
    xt = torch.tensor(rng.uniform([-1, 0], [1, 1],
                      (budget.pinn_colloc, 2)), dtype=torch.float32)
    x_ic = torch.tensor(
        np.stack([rng.uniform(-1, 1, budget.pinn_bc),
                  np.zeros(budget.pinn_bc)], -1), dtype=torch.float32)
    u_ic = -torch.sin(np.pi * x_ic[:, :1])
    t_bc = rng.uniform(0, 1, budget.pinn_bc)
    x_bc = torch.tensor(
        np.stack([np.where(rng.random(budget.pinn_bc) < 0.5, -1.0, 1.0),
                  t_bc], -1), dtype=torch.float32)

    if fbpinn:
        # 4 overlapping subdomains in x, smooth cosine windows (vectorized)
        centers = torch.tensor(np.linspace(-0.75, 0.75, 4),
                               dtype=torch.float32)
        half = 0.5 * 1.25  # overlap factor
        nets = EnsembleMLP(4, 2, width=32, depth=2)

        def model_eval(z):
            xi = (z[None, :, :1] - centers[:, None, None]) / half  # (S,N,1)
            w = torch.cos(np.pi / 2 * torch.clamp(xi, -1, 1))**2 \
                * (xi.abs() < 1).float()
            tt = (2 * z[None, :, 1:] - 1).expand(4, -1, -1)
            out = (w * nets(torch.cat([xi, tt], dim=2))).sum(0)
            return out / (w.sum(0) + 1e-6)
        params = list(nets.parameters())
        n_params = sum(p.numel() for p in params)
        model = nets
    else:
        model = MLP(2, 1)
        model_eval = model
        params = list(model.parameters())
        n_params = count_params(model)

    opt = torch.optim.Adam(params, lr=budget.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, budget.pinn_iters)
    xt_r = xt.clone().requires_grad_(True)
    t0 = time.perf_counter()
    for _ in range(budget.pinn_iters):
        opt.zero_grad()
        u = model_eval(xt_r)
        g = grad(u, xt_r)
        u_x, u_t = g[:, :1], g[:, 1:]
        u_xx = grad(u_x, xt_r)[:, :1]
        res = u_t + u * u_x - NU * u_xx
        loss = (res**2).mean() + 10 * ((model_eval(x_ic) - u_ic)**2).mean() \
               + 10 * (model_eval(x_bc)**2).mean()
        loss.backward()
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    xs = np.linspace(-1, 1, 256)
    ts = np.linspace(0, 1, 100)
    X, T = np.meshgrid(xs, ts)
    zin = torch.tensor(np.stack([X.ravel(), T.ravel()], -1),
                       dtype=torch.float32)
    with torch.no_grad():
        pred = model_eval(zin).cpu().numpy().reshape(100, 256)
        infer_s = timed_infer(lambda: model_eval(zin))
    ref = burgers_exact(1.0, 0.0, xs, ts)
    return rel_l2(pred, ref), train_s, infer_s, \
        budget.pinn_iters * budget.pinn_colloc, n_params


# --------------------------- operator models (Burgers) ----------------------


class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        scale = 1 / (cin * cout)
        self.w = nn.Parameter(scale * torch.randn(cin, cout, m1, m2,
                                                  dtype=torch.cfloat))

    def forward(self, x):
        B = x.shape[0]
        xf = torch.fft.rfft2(x)
        out = torch.zeros(B, self.w.shape[1], x.shape[-2],
                          x.shape[-1] // 2 + 1, dtype=torch.cfloat)
        m1 = min(self.m1, x.shape[-2] // 2)
        m2 = min(self.m2, x.shape[-1] // 2 + 1)
        out[:, :, :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, :m1, :m2], self.w[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, -m1:, :m2], self.w[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=x.shape[-2:])


class FNO2d(nn.Module):
    """Minimal FNO with domain padding for non-periodic inputs.

    Padding (pad_frac of each spatial dim, cropped after the network) is
    the standard remedy for non-periodic domains used in the reference FNO
    implementation. Without it, evaluating at resolutions that are exact
    power-of-two multiples of the training grid produces spurious
    near-Nyquist output content (boundary-discontinuity artifact); see
    diag_nyquist.py / diag_fix.py for the diagnosis.
    """

    def __init__(self, cin, width=24, m1=12, m2=12, depth=4,
                 pad_frac=0.125):
        super().__init__()
        self.pad_frac = pad_frac
        self.lift = nn.Conv2d(cin, width, 1)
        self.spec = nn.ModuleList(
            [SpectralConv2d(width, width, m1, m2) for _ in range(depth)])
        self.lin = nn.ModuleList(
            [nn.Conv2d(width, width, 1) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(),
                                  nn.Conv2d(64, 1, 1))

    def forward(self, x):           # x: (B, cin, H, W)
        s1, s2 = x.shape[-2], x.shape[-1]
        p1, p2 = int(s1 * self.pad_frac), int(s2 * self.pad_frac)
        x = torch.nn.functional.pad(x, (0, p2, 0, p1))
        x = self.lift(x)
        for s, l in zip(self.spec, self.lin):
            x = torch.nn.functional.gelu(s(x) + l(x))
        return self.proj(x)[..., :s1, :s2]   # (B, 1, H, W)


class DeepONet(nn.Module):
    def __init__(self, m_sensors, coord_dim, p=64, width=128):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(m_sensors, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, p))
        self.trunk = nn.Sequential(
            nn.Linear(coord_dim, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, p), nn.Tanh())
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, a, coords):   # a: (B, m), coords: (N, d)
        b = self.branch(a)          # (B, p)
        t = self.trunk(coords)      # (N, p)
        return b @ t.T + self.bias  # (B, N)


def burgers_dataset(budget: Budget, seed=1234):
    """Family u0 = -(a sin(pi x) + b sin(2 pi x)); full field on 128 x 26."""
    rng = np.random.default_rng(seed)
    n = budget.n_train + budget.n_test
    A = rng.uniform(0.6, 1.4, n)
    Bc = rng.uniform(-0.4, 0.4, n)
    xs = np.linspace(-1, 1, 128)
    ts = np.linspace(0, 0.5, 26)
    U = np.zeros((n, 26, 128))
    U0 = np.zeros((n, 128))
    for i in range(n):
        U[i] = burgers_exact(A[i], Bc[i], xs, ts)
        U0[i] = U[i, 0]
    return xs, ts, U0.astype(np.float32), U.astype(np.float32)


def make_burgers_input(U0, xs, ts):
    """(B, 3, nt, nx): broadcast u0 + coordinate channels."""
    B = U0.shape[0]
    nt, nx = len(ts), len(xs)
    u0 = np.broadcast_to(U0[:, None, None, :], (B, 1, nt, nx))
    xg = np.broadcast_to(xs[None, None, None, :], (B, 1, nt, nx))
    tg = np.broadcast_to(ts[None, None, :, None], (B, 1, nt, nx))
    return np.concatenate([u0, xg, tg], axis=1).astype(np.float32)


def burgers_residual(u, u0, xs, ts):
    """FD residual of u_t + u u_x - nu u_xx on the output grid (interior)."""
    dx = float(xs[1] - xs[0])
    dt = float(ts[1] - ts[0])
    u_t = (u[:, :, 2:, :] - u[:, :, :-2, :]) / (2 * dt)
    u_x = (u[:, :, :, 2:] - u[:, :, :, :-2]) / (2 * dx)
    u_xx = (u[:, :, :, 2:] - 2 * u[:, :, :, 1:-1] + u[:, :, :, :-2]) / dx**2
    core = u[:, :, 1:-1, 1:-1]
    return u_t[:, :, :, 1:-1] + core * u_x[:, :, 1:-1, :] \
        - NU * u_xx[:, :, 1:-1, :]


def train_operator_burgers(budget, seed, kind, n_labeled):
    torch.manual_seed(seed)
    xs, ts, U0, U = BURGERS_DATA
    ntr = budget.n_train
    Xtr = make_burgers_input(U0[:ntr], xs, ts)
    Xte = make_burgers_input(U0[ntr:], xs, ts)
    Ytr, Yte = U[:ntr], U[ntr:]
    res_evals = 0

    if kind == "deeponet":
        model = DeepONet(128, 2)
        X, T = np.meshgrid(xs, ts)
        coords = torch.tensor(np.stack([X.ravel(), T.ravel()], -1),
                              dtype=torch.float32)
        a_tr = torch.tensor(U0[:n_labeled])
        y_tr = torch.tensor(Ytr[:n_labeled].reshape(n_labeled, -1))
        opt = torch.optim.Adam(model.parameters(), lr=budget.lr)
        t0 = time.perf_counter()
        for _ in range(budget.op_epochs * max(1, budget.n_train
                                              // budget.op_batch)):
            idx = torch.randint(0, n_labeled, (budget.op_batch,))
            opt.zero_grad()
            loss = ((model(a_tr[idx], coords) - y_tr[idx])**2).mean()
            loss.backward()
            opt.step()
        train_s = time.perf_counter() - t0
        a_te = torch.tensor(U0[ntr:])
        with torch.no_grad():
            pred = model(a_te, coords).cpu().numpy().reshape(Yte.shape)
            infer_s = timed_infer(lambda: model(a_te[:1], coords))
    else:  # fno / pino
        model = FNO2d(3, width=24, m1=8, m2=16)
        xt_lab = torch.tensor(Xtr[:n_labeled])
        yt_lab = torch.tensor(Ytr[:n_labeled])[:, None]
        xt_all = torch.tensor(Xtr)
        u0_all = torch.tensor(U0[:ntr])
        opt = torch.optim.Adam(model.parameters(), lr=budget.lr)
        nb = max(1, ntr // budget.op_batch)
        t0 = time.perf_counter()
        for _ in range(budget.op_epochs):
            for _ in range(nb):
                opt.zero_grad()
                il = torch.randint(0, n_labeled, (min(budget.op_batch,
                                                      n_labeled),))
                loss = ((model(xt_lab[il]) - yt_lab[il])**2).mean()
                if kind == "pino":
                    ia = torch.randint(0, ntr, (budget.op_batch,))
                    out = model(xt_all[ia])
                    r = burgers_residual(out, u0_all[ia], xs, ts)
                    ic = ((out[:, :, 0, :] - u0_all[ia][:, None, :])**2).mean()
                    bc = (out[:, :, :, 0]**2).mean() + \
                         (out[:, :, :, -1]**2).mean()
                    loss = loss + 0.1 * (r**2).mean() + 5 * ic + 5 * bc
                    res_evals += budget.op_batch * r.shape[-1] * r.shape[-2]
                loss.backward()
                opt.step()
        train_s = time.perf_counter() - t0
        xte_t = torch.tensor(Xte)
        with torch.no_grad():
            pred = model(xte_t).cpu().numpy()[:, 0]
            infer_s = timed_infer(lambda: model(xte_t[:1]))
    err = rel_l2(pred, Yte)
    return err, train_s, infer_s, res_evals, count_params(model)


# ============================================================================
# 2. DARCY 2D  --  -div(a grad u) = 1 on (0,1)^2, u=0 on boundary
# ============================================================================


def gaussian_blur(z, sigma):
    """Separable Gaussian blur (avoids scipy.ndimage import weight)."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(z, sigma, mode="reflect")


def darcy_fields(n_samples, s, seed):
    rng = np.random.default_rng(seed)
    fields = []
    for _ in range(n_samples):
        z = gaussian_blur(rng.standard_normal((s, s)), sigma=s / 12)
        z = z / (z.std() + 1e-9)
        fields.append(np.exp(z).astype(np.float32))
    return np.stack(fields)


def darcy_solve(a):
    """5-point FD with harmonic face coefficients; f=1; Dirichlet 0."""
    s = a.shape[0]
    h = 1.0 / (s - 1)
    n = s - 2

    def hm(p, q):
        return 2 * p * q / (p + q + 1e-12)

    aE = hm(a[1:-1, 1:-1], a[1:-1, 2:])
    aW = hm(a[1:-1, 1:-1], a[1:-1, :-2])
    aN = hm(a[1:-1, 1:-1], a[2:, 1:-1])
    aS = hm(a[1:-1, 1:-1], a[:-2, 1:-1])
    diag = (aE + aW + aN + aS).ravel() / h**2
    east = (-aE / h**2).ravel()[:-1]
    west = (-aW / h**2).ravel()[1:]
    north = (-aN / h**2).ravel()[:-n]
    south = (-aS / h**2).ravel()[n:]
    # zero couplings across row boundaries
    east[np.arange(1, n * n) % n == 0] = 0
    west[np.arange(n * n - 1) % n == 0] = 0
    A = sp.diags([diag, east, west, north, south],
                 [0, 1, -1, n, -n], format="csr")
    f = np.ones(n * n)
    u = spla.spsolve(A, f)
    out = np.zeros((s, s), dtype=np.float32)
    out[1:-1, 1:-1] = u.reshape(n, n)
    return out


def upsample_field(a, s_to):
    """Bilinear upsample of coefficient field for the fine reference solve."""
    t = torch.tensor(a[None, None])
    return torch.nn.functional.interpolate(
        t, size=(s_to, s_to), mode="bilinear", align_corners=True
    ).cpu().numpy()[0, 0]


def train_pinn_darcy(budget, seed, a_field):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    s = a_field.shape[0]
    gx = np.linspace(0, 1, s)
    # precompute a and grad(a) at collocation points by interpolation
    from scipy.interpolate import RegularGridInterpolator
    ax, ay = np.gradient(a_field, gx, gx)
    ia = RegularGridInterpolator((gx, gx), a_field)
    iax = RegularGridInterpolator((gx, gx), ax)
    iay = RegularGridInterpolator((gx, gx), ay)
    pts = rng.uniform(0.0, 1.0, (budget.pinn_colloc, 2))
    a_c = torch.tensor(ia(pts), dtype=torch.float32)[:, None]
    ax_c = torch.tensor(iax(pts), dtype=torch.float32)[:, None]
    ay_c = torch.tensor(iay(pts), dtype=torch.float32)[:, None]
    xy = torch.tensor(pts, dtype=torch.float32).requires_grad_(True)
    nb = budget.pinn_bc
    bc = rng.uniform(0, 1, (nb, 2))
    side = rng.integers(0, 4, nb)
    bc[side == 0, 0] = 0; bc[side == 1, 0] = 1
    bc[side == 2, 1] = 0; bc[side == 3, 1] = 1
    bc_t = torch.tensor(bc, dtype=torch.float32)

    model = MLP(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=budget.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, budget.pinn_iters)
    t0 = time.perf_counter()
    for _ in range(budget.pinn_iters):
        opt.zero_grad()
        u = model(xy)
        g = grad(u, xy)
        u_x, u_y = g[:, :1], g[:, 1:]
        u_xx = grad(u_x, xy)[:, :1]
        u_yy = grad(u_y, xy)[:, 1:]
        # -div(a grad u) = -(a (uxx+uyy) + ax ux + ay uy) = 1
        res = -(a_c * (u_xx + u_yy) + ax_c * u_x + ay_c * u_y) - 1.0
        loss = (res**2).mean() + 100 * (model(bc_t)**2).mean()
        loss.backward()
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    X, Y = np.meshgrid(gx, gx, indexing="xy")
    zin = torch.tensor(np.stack([Y.ravel(), X.ravel()], -1),
                       dtype=torch.float32)  # match (row=y? ) consistent below
    with torch.no_grad():
        pred = model(zin).cpu().numpy().reshape(s, s)
        infer_s = timed_infer(lambda: model(zin))
    return pred, train_s, infer_s, \
        budget.pinn_iters * budget.pinn_colloc, count_params(model)


def darcy_residual(u, a, h):
    """FD residual of -div(a grad u) - 1 on interior nodes (torch, batched).
    u: (B,1,s,s); a: (B,1,s,s)"""
    def hm(p, q):
        return 2 * p * q / (p + q + 1e-12)
    aE = hm(a[:, :, 1:-1, 1:-1], a[:, :, 1:-1, 2:])
    aW = hm(a[:, :, 1:-1, 1:-1], a[:, :, 1:-1, :-2])
    aN = hm(a[:, :, 1:-1, 1:-1], a[:, :, 2:, 1:-1])
    aS = hm(a[:, :, 1:-1, 1:-1], a[:, :, :-2, 1:-1])
    c = u[:, :, 1:-1, 1:-1]
    flux = (aE * (u[:, :, 1:-1, 2:] - c) + aW * (u[:, :, 1:-1, :-2] - c)
            + aN * (u[:, :, 2:, 1:-1] - c) + aS * (u[:, :, :-2, 1:-1] - c))
    return -flux / h**2 - 1.0


def train_operator_darcy(budget, seed, kind, n_labeled):
    torch.manual_seed(seed)
    A, U = DARCY_DATA
    s = A.shape[-1]
    ntr = budget.n_train
    gx = np.linspace(0, 1, s).astype(np.float32)
    Xg, Yg = np.meshgrid(gx, gx, indexing="ij")

    def inputs(Af):
        B = Af.shape[0]
        return np.stack([Af,
                         np.broadcast_to(Xg, (B, s, s)),
                         np.broadcast_to(Yg, (B, s, s))], 1).astype(np.float32)

    scale = float(U[:ntr].std())
    res_evals = 0
    if kind == "deeponet":
        model = DeepONet(256, 2)
        sub = A[:, ::s // 16, ::s // 16].reshape(A.shape[0], -1)
        coords = torch.tensor(np.stack([Xg.ravel(), Yg.ravel()], -1))
        a_tr = torch.tensor(sub[:n_labeled])
        y_tr = torch.tensor(U[:n_labeled].reshape(n_labeled, -1) / scale)
        opt = torch.optim.Adam(model.parameters(), lr=budget.lr)
        t0 = time.perf_counter()
        for _ in range(budget.op_epochs * max(1, ntr // budget.op_batch)):
            idx = torch.randint(0, n_labeled, (budget.op_batch,))
            opt.zero_grad()
            ((model(a_tr[idx], coords) - y_tr[idx])**2).mean().backward()
            opt.step()
        train_s = time.perf_counter() - t0
        a_te = torch.tensor(sub[ntr:])
        with torch.no_grad():
            pred = model(a_te, coords).cpu().numpy().reshape(-1, s, s) * scale
            infer_s = timed_infer(lambda: model(a_te[:1], coords))
    else:
        model = FNO2d(3, width=24, m1=12, m2=12)
        X_all = torch.tensor(inputs(A[:ntr]))
        y_lab = torch.tensor(U[:n_labeled][:, None] / scale)
        a_all = torch.tensor(A[:ntr][:, None])
        h = 1.0 / (s - 1)
        opt = torch.optim.Adam(model.parameters(), lr=budget.lr)
        nb = max(1, ntr // budget.op_batch)
        t0 = time.perf_counter()
        for _ in range(budget.op_epochs):
            for _ in range(nb):
                opt.zero_grad()
                il = torch.randint(0, n_labeled,
                                   (min(budget.op_batch, n_labeled),))
                loss = ((model(X_all[il]) - y_lab[il])**2).mean()
                if kind == "pino":
                    ia = torch.randint(0, ntr, (budget.op_batch,))
                    out = model(X_all[ia]) * scale
                    r = darcy_residual(out, a_all[ia], h)
                    bcl = (out[:, :, 0]**2).mean() + (out[:, :, -1]**2).mean() \
                        + (out[:, :, :, 0]**2).mean() + (out[:, :, :, -1]**2).mean()
                    loss = loss + 1e-3 * (r**2).mean() + 10 * bcl / scale**2
                    res_evals += budget.op_batch * (s - 2)**2
                loss.backward()
                opt.step()
        train_s = time.perf_counter() - t0
        X_te = torch.tensor(inputs(A[ntr:]))
        with torch.no_grad():
            pred = model(X_te).cpu().numpy()[:, 0] * scale
            infer_s = timed_infer(lambda: model(X_te[:1]))
    err = rel_l2(pred, U[ntr:])
    return err, train_s, infer_s, res_evals, count_params(model)


# ============================================================================
# 3. HELMHOLTZ 2D -- Lap u + k^2 u = f on (-1,1)^2, u* = sin(a1 pi x) sin(a2 pi y)
# ============================================================================

HA1, HA2, HK = 6, 6, 1.0


def helm_exact(X, Y):
    return np.sin(HA1 * np.pi * X) * np.sin(HA2 * np.pi * Y)


def helm_f(X, Y):
    lap = -((HA1 * np.pi)**2 + (HA2 * np.pi)**2)
    return (lap + HK**2) * helm_exact(X, Y)


def helm_fd(s=128):
    h = 2.0 / (s - 1)
    n = s - 2
    gx = np.linspace(-1, 1, s)
    X, Y = np.meshgrid(gx, gx, indexing="ij")
    main = (-4 / h**2 + HK**2) * np.ones(n * n)
    off = np.ones(n * n - 1) / h**2
    off[np.arange(1, n * n) % n == 0] = 0
    far = np.ones(n * n - n) / h**2
    A = sp.diags([main, off, off, far, far], [0, 1, -1, n, -n], format="csr")
    f = helm_f(X, Y)[1:-1, 1:-1].ravel()
    u = spla.spsolve(A, f)
    out = np.zeros((s, s))
    out[1:-1, 1:-1] = u.reshape(n, n)
    return gx, out


def train_pinn_helm(budget, seed, variant="pinn"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, (budget.pinn_colloc, 2))
    xy = torch.tensor(pts, dtype=torch.float32).requires_grad_(True)
    Xc, Yc = pts[:, 0], pts[:, 1]
    f_c = torch.tensor(helm_f(Xc, Yc), dtype=torch.float32)[:, None]
    nb = budget.pinn_bc
    bc = rng.uniform(-1, 1, (nb, 2))
    side = rng.integers(0, 4, nb)
    bc[side == 0, 0] = -1; bc[side == 1, 0] = 1
    bc[side == 2, 1] = -1; bc[side == 3, 1] = 1
    bc_t = torch.tensor(bc, dtype=torch.float32)

    if variant == "ff":
        freqs = torch.tensor(
            np.concatenate([np.eye(2) * f for f in
                            [np.pi, 2 * np.pi, 4 * np.pi, 6 * np.pi, 8 * np.pi]],
                           axis=1), dtype=torch.float32)
        model = MLP(2, 1, fourier_B=freqs)
        model_eval = model
        params = list(model.parameters())
    elif variant == "fbpinn":
        cs = np.linspace(-0.75, 0.75, 4)
        cxg, cyg = np.meshgrid(cs, cs)
        centers = torch.tensor(np.stack([cxg.ravel(), cyg.ravel()], -1),
                               dtype=torch.float32)  # (16, 2)
        half = 0.5 * 1.25
        nets = EnsembleMLP(16, 2, width=16, depth=2)

        def model_eval(z):
            xi = (z[None, :, :] - centers[:, None, :]) / half  # (16, N, 2)
            w2 = torch.cos(np.pi / 2 * torch.clamp(xi, -1, 1))**2 \
                * (xi.abs() < 1).float()
            w = w2[..., :1] * w2[..., 1:]
            out = (w * nets(xi)).sum(0)
            return out / (w.sum(0) + 1e-6)
        params = list(nets.parameters())
        model = nets
    else:
        model = MLP(2, 1)
        model_eval = model
        params = list(model.parameters())
    if variant != "fbpinn":
        model_eval = model
    n_params = sum(p.numel() for p in params)

    opt = torch.optim.Adam(params, lr=budget.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, budget.pinn_iters)
    t0 = time.perf_counter()
    for _ in range(budget.pinn_iters):
        opt.zero_grad()
        u = model_eval(xy)
        g = grad(u, xy)
        u_xx = grad(g[:, :1], xy)[:, :1]
        u_yy = grad(g[:, 1:], xy)[:, 1:]
        res = u_xx + u_yy + HK**2 * u - f_c
        loss = (res**2).mean() / 1000.0 + 100 * (model_eval(bc_t)**2).mean()
        loss.backward()
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    gx = np.linspace(-1, 1, 128)
    X, Y = np.meshgrid(gx, gx, indexing="ij")
    zin = torch.tensor(np.stack([X.ravel(), Y.ravel()], -1),
                       dtype=torch.float32)
    with torch.no_grad():
        pred = model_eval(zin).cpu().numpy().reshape(128, 128)
        infer_s = timed_infer(lambda: model_eval(zin))
    ref = helm_exact(X, Y)
    return rel_l2(pred, ref), train_s, infer_s, \
        budget.pinn_iters * budget.pinn_colloc, n_params


# ============================================================================
# Driver
# ============================================================================

BURGERS_DATA = None
DARCY_DATA = None


def main():
    global BURGERS_DATA, DARCY_DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    budget = smoke_budget() if args.smoke else Budget()
    torch.set_default_device(DEVICE)
    print(f"device={DEVICE}, smoke={args.smoke}")
    t_all = time.perf_counter()

    # ---------------- sanity checks on reference solutions -----------------
    xs = np.linspace(-1, 1, 256)
    ic_err = rel_l2(burgers_exact(1.0, 0.0, xs, [1e-6])[0],
                    -np.sin(np.pi * xs))
    print(f"sanity Burgers Cole-Hopf vs IC at t~0: relL2={ic_err:.2e}")
    assert ic_err < 1e-3

    gx, u_fd = helm_fd(256)
    X, Y = np.meshgrid(gx, gx, indexing="ij")
    helm_fd_err = rel_l2(u_fd, helm_exact(X, Y))
    print(f"sanity Helmholtz FD(256) vs analytic: relL2={helm_fd_err:.2e}")

    # ------------------------------ Burgers --------------------------------
    print("\n=== Burgers 1D (nu=0.01/pi) ===")
    ts_eval = np.linspace(0, 1, 100)
    ref = burgers_exact(1.0, 0.0, xs, ts_eval)
    t0 = time.perf_counter()
    xs_fd, u_fd_b = burgers_fd_solve(1.0, 0.0, nx=256, ts=ts_eval)
    fd_time = time.perf_counter() - t0
    ref_on_fd = burgers_exact(1.0, 0.0, xs_fd, ts_eval)
    record("Burgers", "Classical FD", [rel_l2(u_fd_b, ref_on_fd)],
           [fd_time], [fd_time], 0, 0, "FD 256, RK45, single instance")

    for name, fb in [("PINN", False), ("FBPINN-lite", True)]:
        errs, tts, its = [], [], []
        for sd in budget.seeds:
            e, tt, it, re_, npar = train_pinn_burgers(budget, sd, fbpinn=fb)
            errs.append(e); tts.append(tt); its.append(it)
        record("Burgers", name, errs, tts, its, re_, npar, "single instance")

    print("generating Burgers operator dataset ...")
    BURGERS_DATA = burgers_dataset(budget)
    for name, kind, nlab in [
            (f"FNO ({budget.n_train} lab.)", "fno", budget.n_train),
            (f"FNO ({budget.n_train_small} lab.)", "fno",
             budget.n_train_small),
            (f"DeepONet ({budget.n_train} lab.)", "deeponet", budget.n_train),
            (f"PINO ({budget.n_train_small} lab.+res)", "pino",
             budget.n_train_small)]:
        errs, tts, its = [], [], []
        for sd in budget.seeds:
            e, tt, it, re_, npar = train_operator_burgers(
                budget, sd, kind, nlab)
            errs.append(e); tts.append(tt); its.append(it)
        record("Burgers", name, errs, tts, its, re_, npar,
               "operator task: u0 -> u(x,t)")

    # ------------------------------- Darcy ---------------------------------
    print("\n=== Darcy 2D (-div(a grad u)=1) ===")
    s = 64
    n_all = budget.n_train + budget.n_test
    A_fields = darcy_fields(n_all, s, seed=99)
    t0 = time.perf_counter()
    U_sols = np.stack([darcy_solve(a) for a in A_fields])
    gen_time = time.perf_counter() - t0
    print(f"  dataset: {n_all} FD solves in {gen_time:.1f}s")
    DARCY_DATA = (A_fields, U_sols)

    # single-instance reference at 4x resolution
    a0_fine = upsample_field(A_fields[0], 4 * (s - 1) + 1)
    u_ref_fine = darcy_solve(a0_fine)
    u_ref = u_ref_fine[::4, ::4]
    t0 = time.perf_counter()
    u_coarse = darcy_solve(A_fields[0])
    fd_time = time.perf_counter() - t0
    record("Darcy", "Classical FD", [rel_l2(u_coarse, u_ref)],
           [fd_time], [fd_time], 0, 0, "FD 64^2 vs 253^2 reference")

    errs, tts, its = [], [], []
    for sd in budget.seeds:
        pred, tt, it, re_, npar = train_pinn_darcy(budget, sd, A_fields[0])
        errs.append(rel_l2(pred, u_ref)); tts.append(tt); its.append(it)
    record("Darcy", "PINN", errs, tts, its, re_, npar, "single instance")

    for name, kind, nlab in [
            (f"FNO ({budget.n_train} lab.)", "fno", budget.n_train),
            (f"FNO ({budget.n_train_small} lab.)", "fno",
             budget.n_train_small),
            (f"DeepONet ({budget.n_train} lab.)", "deeponet", budget.n_train),
            (f"PINO ({budget.n_train_small} lab.+res)", "pino",
             budget.n_train_small)]:
        errs, tts, its = [], [], []
        for sd in budget.seeds:
            e, tt, it, re_, npar = train_operator_darcy(budget, sd, kind, nlab)
            errs.append(e); tts.append(tt); its.append(it)
        record("Darcy", name, errs, tts, its, re_, npar,
               "operator task: a -> u")

    # ----------------------------- Helmholtz -------------------------------
    print("\n=== Helmholtz 2D (a1=a2=6, k=1) ===")
    t0 = time.perf_counter()
    gx, u_fd = helm_fd(128)
    fd_time = time.perf_counter() - t0
    X, Y = np.meshgrid(gx, gx, indexing="ij")
    record("Helmholtz", "Classical FD", [rel_l2(u_fd, helm_exact(X, Y))],
           [fd_time], [fd_time], 0, 0, "FD 128^2 vs analytic")

    for name, var in [("PINN", "pinn"), ("FF-PINN", "ff"),
                      ("FBPINN-lite", "fbpinn")]:
        errs, tts, its = [], [], []
        for sd in budget.seeds:
            e, tt, it, re_, npar = train_pinn_helm(budget, sd, variant=var)
            errs.append(e); tts.append(tt); its.append(it)
        record("Helmholtz", name, errs, tts, its, re_, npar,
               "single instance")

    # ------------------------------- output --------------------------------
    out_csv = "benchmark_results.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem", "method", "rel_l2_mean", "rel_l2_std",
                    "train_s", "infer_s", "residual_evals", "params",
                    "peak_mem_mb", "note"])
        for r in RESULTS:
            w.writerow([r.problem, r.method, f"{r.rel_l2_mean:.4e}",
                        f"{r.rel_l2_std:.1e}", f"{r.train_s:.2f}",
                        f"{r.infer_s:.5f}", f"{r.res_evals:.3e}",
                        r.params, f"{r.peak_mem_mb:.0f}", r.note])
    cfg = {k: getattr(budget, k) for k in
           ("pinn_iters", "pinn_colloc", "pinn_bc", "op_epochs", "op_batch",
            "n_train", "n_train_small", "n_test", "seeds", "lr")}
    with open("benchmark_config.json", "w") as fh:
        json.dump(cfg, fh, indent=2, default=list)
    print(f"\nwrote {out_csv}; total wall time "
          f"{(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
