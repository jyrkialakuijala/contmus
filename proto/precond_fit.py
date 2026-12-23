"""Converged fit of the shared-c readings model of ideas_wave2b.BlockSobolevSSLR (same objective:
mean cross-entropy + ‖W‖²/(2Cn) + (‖θ‖² + γ₂‖D₂c‖²)/(2 C_c n), free b, Σc = 1).

Plain L-BFGS needs thousands of steps when C ≥ 100: the curvature along a principal axis of x is
about h·s/n + 1/(Cn), and the eigenvalues s of xᵀx span many decades. Here
  1. x is replaced by its coordinates on its principal axes (a rotation, so ‖W‖ and the
     predictions are unchanged; at most min(n, d) of them, which also makes a step cheaper);
  2. every axis is scaled by the inverse root of that curvature, θ by a Cholesky factor of its own;
  3. h, the mean p(1 − p), is re-estimated and the fit restarted from where it stands, until the
     gradient norm in the scaled coordinates is below `tol` for every setting."""
import math

import torch

import sslr
from ideas_next import _diff2, _helmert_Q


class Axes:
    """Principal axes (no centring) of training rows, shared by all settings."""

    def __init__(self, x):
        n, d = x.shape
        if n == 0 or d == 0:
            raise ValueError(f"Axes: need a non-empty matrix, got shape {tuple(x.shape)}")
        if d > n:
            s, U = torch.linalg.eigh(x @ x.T)
            keep = s > 1e-10 * s[-1] if s[-1] > 0 else s > 0
            self.s, self.V = s[keep], x.T @ (U[:, keep] / s[keep].sqrt())
        else:
            s, V = torch.linalg.eigh(x.T @ x)
            keep = s > 1e-10 * s[-1] if s[-1] > 0 else s > 0
            self.s, self.V = s[keep], V[:, keep]
        if len(self.s) == 0:
            raise ValueError("Axes: training matrix is all zeros, so it has no principal axes")

    def __call__(self, x):
        return x @ self.V


class Fit:
    """Parameters of every setting: W (G, r, K) on the axes, b (G, K), c (G, L)."""

    def __init__(self, axes, W, b, c, grad, steps):
        self.axes, self.W, self.b, self.c, self.grad, self.steps = axes, W, b, c, grad, steps

    def __call__(self, x, F):
        return (torch.einsum("nd,gdk->gnk", self.axes(x), self.W) + self.b[:, None]
                + torch.einsum("nkl,gl->gnk", F, self.c))


def smoothness(L, blocks, dt, dev):
    rows = [torch.nn.functional.pad(_diff2(e - s, dt, dev), (s, L - e)) for s, e in blocks if e - s >= 3]
    return torch.cat(rows) if rows else torch.zeros(0, L, dtype=dt, device=dev)


def fit(x, y, F, grid, K, blocks, tol=1e-6, rounds=8, steps=150, axes=None):
    n, L, dt, dev = len(x), F.shape[2], x.dtype, x.device
    axes = axes if axes is not None else Axes(x)
    z, s, r = axes(x), axes.s, len(axes.s)
    Q, D2 = _helmert_Q(L, dt, dev), smoothness(L, blocks, dt, dev)
    M, T = F @ Q, D2 @ Q                              # readings and smoothness on the hyperplane
    Mc = (M - M.mean(1, keepdim=True)).reshape(-1, L - 1)
    MM, base, eye = Mc.T @ Mc / (n * K), F.mean(2), torch.eye(L - 1, dtype=dt, device=dev)
    d0 = D2.sum(1) / L
    G = len(grid)
    W, b = torch.zeros(G, r, K, dtype=dt, device=dev), torch.zeros(G, K, dtype=dt, device=dev)
    th, grad, used = torch.zeros(G, L - 1, dtype=dt, device=dev), torch.zeros(G, dtype=dt, device=dev), 0
    groups = {}
    for g, e in enumerate(grid):
        groups.setdefault(e[0], []).append(g)
    warm = None
    for C in sorted(groups):                          # from strong to weak penalty, warm-started
        ix = groups[C]
        lam = 1.0 / (2.0 * C * n)
        lc = torch.tensor([1.0 / (2.0 * grid[g][1] * n) for g in ix], dtype=dt, device=dev)
        g2 = torch.tensor([grid[g][2] for g in ix], dtype=dt, device=dev)
        if warm is not None and len(warm[0]) == len(ix):
            W[ix], b[ix], th[ix] = warm
        for _ in range(rounds):
            with torch.no_grad():
                P = torch.softmax(torch.einsum("nd,gdk->gnk", z, W[ix]) + b[ix][:, None]
                                  + base[None] + torch.einsum("nkl,gl->gnk", M, th[ix]), -1)
                h = (P * (1 - P)).mean((1, 2)).clamp_min(1e-6)
                dW = 1.0 / torch.sqrt(h[:, None] * s[None] / n + 2 * lam)[:, :, None]
                db = 1.0 / torch.sqrt(h)[:, None]
                H = (K * h)[:, None, None] * MM + 2 * lc[:, None, None] * (eye + g2[:, None, None] * (T.T @ T))
                R = torch.linalg.inv(torch.linalg.cholesky(H)).transpose(1, 2)        # θ = R φ
                A, a, B = W[ix] / dW, b[ix] / db, torch.linalg.solve(R, th[ix][:, :, None])[:, :, 0]
            p = [v.clone().requires_grad_(True) for v in (A, a, B)]
            opt = torch.optim.LBFGS(p, lr=1.0, max_iter=steps, history_size=30, tolerance_grad=0.1 * tol,
                                    tolerance_change=0.0, line_search_fn="strong_wolfe")

            def loss():
                Wg, bg, tg = p[0] * dW, p[1] * db, torch.einsum("gij,gj->gi", R, p[2])
                o = (torch.einsum("nd,gdk->gnk", z, Wg) + bg[:, None] + base[None]
                     + torch.einsum("nkl,gl->gnk", M, tg))
                return (sslr.bits(o, y, False).mean(1) * sslr.LN2 + lam * (Wg ** 2).sum((1, 2))
                        + lc * ((tg ** 2).sum(1) + g2 * ((d0[None] + tg @ T.T) ** 2).sum(1)))

            def closure():
                opt.zero_grad()
                v = loss().sum()
                v.backward()
                return v
            opt.step(closure)
            used += opt.state[opt.param_groups[0]["params"][0]].get("n_iter", 0)
            closure()
            with torch.no_grad():
                W[ix], b[ix] = p[0] * dW, p[1] * db
                th[ix] = torch.einsum("gij,gj->gi", R, p[2])
                grad[ix] = torch.sqrt((p[0].grad ** 2).sum((1, 2)) + (p[1].grad ** 2).sum(1) + (p[2].grad ** 2).sum(1))
            if float(grad[ix].max()) < tol:
                break
        warm = (W[ix].clone(), b[ix].clone(), th[ix].clone())
    return Fit(axes, W, b, 1.0 / L + th @ Q.T, grad, used)


def objective(W2, c, logits, y, n, grid, blocks):
    """Penalized training objective (nats) of every setting; W2 = ‖W‖² per setting."""
    L = c.shape[1]
    D2 = smoothness(L, blocks, c.dtype, c.device)
    e = [torch.tensor([g[i] for g in grid], dtype=c.dtype, device=c.device) for i in range(3)]
    return (sslr.bits(logits, y, False).mean(1) * sslr.LN2 + W2 / (2 * e[0] * n)
            + (((c - 1 / L) ** 2).sum(1) + e[2] * ((c @ D2.T) ** 2).sum(1)) / (2 * e[1] * n))
