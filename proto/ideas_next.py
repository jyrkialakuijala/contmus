"""Track A prototypes from FurtherImprovementThoughts.md (ideas 600–605):

  600  Exact hyperplane c = (1/L)1 + Qθ + convex Sobolev smoothness (‖θ‖² + γ₂‖D₂c‖²)
  601  LR-backed hierarchical Dirichlet / continuous PPM (density-normalized, zero gate params)
  602  Active-subspace fractional total + shrunk within-class (Σ_W) whitening (fixes 278 nullspace)
  603  Out-of-fold W-subspace memory bank (zero extra metric parameters, targets templated tasks)
  604  Strictly inductive Nyström resolvent / multi-hop graph-diffusion bank (Track A counterpart to 234)
  605  Full-data (stored + val) convex Sobolev SSLR + LR exact ALO full-grid BMA (no val split)
  606  Scale-dependent whitening SSLR (total Σ): ε_j = ε_peak·(τ_j/τ*)² along the 16-level ladder
  607  Scale-dependent whitening SSLR (within-class Σ_W): preserves between-class topic axes at cold scales

All eight ideas are strictly inductive (zero access to test inputs during fitting or graph construction)
and use only the task's own frozen embeddings.
"""
import math

import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, fit_score, idea, ref_cands, with_penalty
from ideas_s4 import d1_median, peak_index
from ideas_x import bank, unit


# ---------------------------------------------------------------- helpers for 600 & 605

def _helmert_Q(L, dtype, device):
    """Exact orthonormal (L, L - 1) Helmert basis of 1^⊥ (1ᵀ Q = 0, Qᵀ Q = I)."""
    Q = torch.zeros(L, L - 1, dtype=dtype, device=device)
    for m in range(1, L):
        s = math.sqrt(m * (m + 1))
        Q[:m, m - 1] = 1.0 / s
        Q[m, m - 1] = -m / s
    return Q


def _diff2(L, dtype, device):
    """Discrete second-difference operator D₂ of shape (L - 2, L) along log τ."""
    D2 = torch.zeros(L - 2, L, dtype=dtype, device=device)
    for j in range(L - 2):
        D2[j, j] = 1.0
        D2[j, j + 1] = -2.0
        D2[j, j + 2] = 1.0
    return D2


class SobolevSSLR(torch.nn.Module):
    """Strictly convex shared-c SSLR on the exact hyperplane Σ c_j = 1:
        c(θ) = (1 / L) 1 + Q θ,    Ω(c) = ‖θ‖² + γ₂ ‖D₂ c‖²
    Eliminates SUM_RATIO = 100 stiffness and the non-convex Σ|c| ring penalty.
    """

    def __init__(self, G, dim, K, L):
        super().__init__()
        dt, dev = torch.get_default_dtype(), torch.get_default_device()
        self.L = L
        self.W = torch.nn.Parameter(torch.zeros(G, dim, K, dtype=dt, device=dev))
        self.b = torch.nn.Parameter(torch.zeros(G, K, dtype=dt, device=dev))
        self.theta = torch.nn.Parameter(torch.zeros(G, L - 1, dtype=dt, device=dev))
        self.register_buffer("Q", _helmert_Q(L, dt, dev))
        self.register_buffer("D2", _diff2(L, dt, dev))

    @property
    def c(self):
        return (1.0 / self.L) + self.theta @ self.Q.T

    def forward(self, x, F):
        z = self.b[:, None, :].expand(-1, len(x), -1) + torch.einsum("nd,gdk->gnk", x, self.W)
        return z + torch.einsum("nkl,gl->gnk", F, self.c)

    def penalty(self):
        return (self.W ** 2).sum((1, 2)) + (self.b ** 2).sum(1)

    def sobolev_penalty(self, gamma2):
        c = self.c
        d2 = c @ self.D2.T
        return (self.theta ** 2).sum(1) + gamma2 * (d2 ** 2).sum(1)


def _fit_sobolev(x, y, F, grid, K):
    """Fit SobolevSSLR batched by C (strictly convex L-BFGS)."""
    G, dim, L, n = len(grid), x.shape[1], F.shape[2], len(x)
    m = SobolevSSLR(G, dim, K, L)
    groups = {}
    for g, entry in enumerate(grid):
        groups.setdefault(entry[0], []).append(g)

    for idxs in groups.values():
        sub_grid = [grid[g] for g in idxs]
        sub = SobolevSSLR(len(sub_grid), dim, K, L)
        lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in sub_grid])
        lam_u = torch.tensor([1.0 / (2.0 * Cu * n) for _, Cu, _ in sub_grid])
        g2 = torch.tensor([g_val for _, _, g_val in sub_grid])
        opt = torch.optim.LBFGS(sub.parameters(), lr=1.0, max_iter=1500, tolerance_grad=1e-9,
                                tolerance_change=1e-13, history_size=50,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (sslr.bits(sub(x, F), y, False).mean(1) * sslr.LN2
                    + lam * sub.penalty() + lam_u * sub.sobolev_penalty(g2)).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            for j, g in enumerate(idxs):
                m.W[g].copy_(sub.W[j])
                m.b[g].copy_(sub.b[j])
                m.theta[g].copy_(sub.theta[j])
    return m


# ---------------------------------------------------------------- 600: Sobolev convex c

@idea(600)
def sobolev_hyperplane(t):
    """Exact hyperplane c = (1/L)1 + Qθ with strictly convex Sobolev smoothness
    ‖θ‖² + γ₂‖D₂c‖² (γ₂ ∈ {4, 20}) across BACKOFF × CS_READ_LOW × CU (96 settings)."""
    grid = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        m = _fit_sobolev(t.xs, t.ys, Fs, grid, t.K)
        vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
        for (C, Cu, g2), (vb, _), (tb, acc) in zip(grid, vs, ts):
            cand.append((vb, tb, acc, f"C={C:g} Cc={Cu:g} γ₂={g2:g} a={a:g} sobolev"))
    return cand


# ---------------------------------------------------------------- 601: LR-backed Dirichlet PPM

def _dir_update(D, Ys, tau, alpha, p_base, d1):
    """Overflow-safe density-normalized conjugate Dirichlet update:
        w̃_i = exp(-(d_i - d₁)/τ),  p_post = (Σ w̃_i y_i + α p_base) / (Σ w̃_i + α).
    """
    s = -(D - d1) / tau
    M = s.max(1, keepdim=True).values.clamp_min(0.0)
    w = torch.exp(s - M)
    a_sc = alpha * torch.exp(-M)
    return (w @ Ys + a_sc * p_base) / (w.sum(1, keepdim=True) + a_sc).clamp_min(1e-12)


@idea(601)
def dirichlet_lr_ppm(t):
    """Zero-gate-parameter LR-backed Dirichlet updating & hierarchical continuous PPM:
    density-normalized kernels anchored at d₁ with full-grid LR-BMA as base measure,
    combined by exact two-level validation-likelihood BMA (τ = 1)."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "Dirichlet-PPM (single class)")]
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    mlr = sslr.fit(t.xs, t.ys, None, lr_grid, False, t.K)
    with torch.no_grad():
        pv_all = torch.softmax(mlr(t.xv, None), -1)
        pt_all = torch.softmax(mlr(t.xt, None), -1)
        iv = torch.arange(len(t.yv))
        ll_lr = torch.log(pv_all[:, iv, t.yv].clamp_min(1e-12)).sum(1)
        wl = torch.softmax(ll_lr, 0)
        pv_lr = torch.einsum("g,gnk->nk", wl, pv_all)
        pt_lr = torch.einsum("g,gnk->nk", wl, pt_all)

        d1 = max(d1_median(t), 1e-4)
        Dv, Dt = dist(t.xv, t.xs), dist(t.xt, t.xs)
        taus_single = [0.17 * d1 * (2.0 ** ((j - 4) / 2.0)) for j in range(8)]
        taus_ppm = [0.17 * d1 * (2.0 ** (k / 2.0)) for k in (4, 3, 2, 1, 0, -1)]

        def eval_family(pairs, name):
            lls = torch.tensor([float(torch.log(pv[iv, t.yv].clamp_min(1e-12)).sum())
                                for pv, _ in pairs])
            lz = float(torch.logsumexp(lls, 0) - math.log(len(pairs)))
            w = torch.softmax(lls, 0)
            Pv = sum(wi * pv for wi, (pv, _) in zip(w, pairs))
            Pt = sum(wi * pt for wi, (_, pt) in zip(w, pairs))
            return name, lz, Pv, Pt

        # Family 1: pure LR-BMA
        fams = [eval_family([(pv_lr, pt_lr)], "LR-BMA")]

        # Family 2: single-scale density-normalized Dirichlet update over (τ, α)
        single_pairs = []
        for tau in taus_single:
            for al in (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0):
                single_pairs.append((
                    _dir_update(Dv, t.Ys, tau, al, pv_lr, d1),
                    _dir_update(Dt, t.Ys, tau, al, pt_lr, d1),
                ))
        fams.append(eval_family(single_pairs, "Dir-1scale"))

        # Family 3: hierarchical coarse-to-fine continuous PPM chained from LR-BMA
        ppm_pairs = []
        for al in (1.0, 2.0, 5.0, 10.0, 25.0, 100.0):
            pv_c, pt_c = pv_lr, pt_lr
            for tau in taus_ppm:
                pv_c = _dir_update(Dv, t.Ys, tau, al, pv_c, d1)
                pt_c = _dir_update(Dt, t.Ys, tau, al, pt_c, d1)
            ppm_pairs.append((pv_c, pt_c))
        fams.append(eval_family(ppm_pairs, "Dir-PPM"))

        lz = torch.tensor([f[1] for f in fams])
        W = torch.softmax(lz, 0)
        Pv = sum(w * f[2] for w, f in zip(W, fams))
        Pt = sum(w * f[3] for w, f in zip(W, fams))
        vb = float(-torch.log2(Pv[iv, t.yv].clamp_min(1e-12)).mean())
        tb = float(-torch.log2(Pt[torch.arange(len(t.yt)), t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        wt = ",".join(f"{f[0]}:{float(w):.2f}" for w, f in zip(W, fams))
    return [(vb, tb, acc, f"Dirichlet-PPM [{wt}]")]


# ---------------------------------------------------------------- 602: Active-subspace + Σ_W whitening

def _active_whiten(X_fit, mu, xs, xv, xt, eps, gamma, denom):
    """Thin-SVD active-subspace spectral power filter with bounded nullspace gain (lbar^-γ),
    eliminating 278's n < d nullspace amplification on unseen test vectors."""
    _, S, Vh = torch.linalg.svd(X_fit, full_matrices=False)
    lam = (S ** 2) / max(denom, 1)
    lbar = (lam.sum() / X_fit.shape[1]).clamp_min(1e-12)
    g_act = (lam + eps * lbar) ** (-gamma)
    g_null = lbar ** (-gamma)
    dg = g_act - g_null

    def apply(x):
        Z = x - mu
        return unit(g_null * Z + ((Z @ Vh.T) * dg) @ Vh)

    return apply(xs), apply(xv), apply(xt)


@idea(602)
def active_lda_whitening(t):
    """Active-subspace fractional total whitening + shrunk within-class (Σ_W) whitening
    at a = 0.003 (plus unwhitened reference), chosen on validation."""
    if t.K < 2:
        return ref_cands(t)
    a = 0.003
    xs0, xv0, xt0, F0 = t.xs, t.xv, t.xt, t._F
    mu = xs0.mean(0)
    Xc = xs0 - mu
    mu_k = (t.Ys.T @ xs0) / t.Ys.sum(0)[:, None].clamp_min(1.0)
    Xw = xs0 - mu_k[t.ys]

    cand, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} unwhitened", coef="shared")
    configs = [
        ("tot", Xc, len(xs0) - 1, 0.1, 0.5),
        ("tot", Xc, len(xs0) - 1, 0.3, 0.5),
        ("tot", Xc, len(xs0) - 1, 0.1, 0.25),
        ("lda", Xw, len(xs0) - t.K, 0.1, 0.5),
        ("lda", Xw, len(xs0) - t.K, 0.3, 0.5),
    ]
    try:
        for kind, Xf, denom, eps, gam in configs:
            ws, wv, wt = _active_whiten(Xf, mu, xs0, xv0, xt0, eps, gam, denom)
            t.xs, t.xv, t.xt = ws, wv, wt
            t._F = {}
            c, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} {kind}(ε={eps:g},γ={gam:g})", coef="shared")
            cand += c
    finally:
        t.xs, t.xv, t.xt, t._F = xs0, xv0, xt0, F0
    return cand


# ---------------------------------------------------------------- 603: Out-of-fold W-subspace bank

@idea(603)
def w_subspace_bank(t):
    """Out-of-fold W-subspace memory bank (zero extra metric parameters): 16-level reading
    bank on standardized 5-fold OOF LR logits next to the dense readings."""
    if t.K < 2:
        return ref_cands(t)
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    mlr = sslr.fit(t.xs, t.ys, None, lr_grid, False, t.K)
    vs = sslr.score(mlr, t.xv, None, t.yv, False)
    best_g = int(np.argmin([v[0] for v in vs]))
    C_best = sslr.CS_FINE[best_g]
    with torch.no_grad():
        zv = mlr(t.xv, None)[best_g]
        zt = mlr(t.xt, None)[best_g]

    ns = len(t.xs)
    zs = torch.zeros(ns, t.K, dtype=t.xs.dtype, device=t.xs.device)
    idx = np.random.default_rng(13).permutation(ns)
    for f in range(5):
        held = torch.as_tensor(np.sort(idx[f::5]), dtype=torch.long)
        keep = torch.as_tensor(np.setdiff1d(idx, idx[f::5]), dtype=torch.long)
        mf = sslr.fit(t.xs[keep], t.ys[keep], None, [(C_best, None, 0.0)], False, t.K)
        with torch.no_grad():
            zs[held] = mf(t.xs[held], None)[0]

    z_mu = zs.mean(0)
    z_sd = zs.std(0) + 1e-6
    zs_n, zv_n, zt_n = ((z - z_mu) / z_sd for z in (zs, zv, zt))
    D_W = ((torch.cdist(zs_n, zs_n) ** 2) / t.K,
           (torch.cdist(zv_n, zs_n) ** 2) / t.K,
           (torch.cdist(zt_n, zs_n) ** 2) / t.K)

    def F(a):
        return tuple(torch.cat([X, B], 2) for X, B in zip(t.F(a), bank(t, D_W, a)))
    return with_penalty(t, sslr.SSLR.level_penalty, " +W-subspace", F=F)


# ---------------------------------------------------------------- 604: Inductive Nyström diffusion bank

@idea(604)
def inductive_diffusion_bank(t):
    """Strictly inductive Nyström resolvent / multi-hop graph diffusion bank (Track A
    counterpart to 234): stored-only k-NN resolvent (I - α S_ss)⁻¹ Y_s for α ∈ {0.5, 0.9},
    5-fold OOF on stored rows and 1-hop Nyström k-NN readout for val/test queries."""
    ns = len(t.xs)
    if ns < 6 or t.K < 2:
        return ref_cands(t)
    tau = LADDER[peak_index(t)]
    k = min(10, ns - 1)
    Ds = dist(t.xs, t.xs)
    Ds.fill_diagonal_(float("inf"))
    top_d, top_i = torch.topk(Ds, k, dim=1, largest=False)
    W = torch.zeros(ns, ns, dtype=t.xs.dtype, device=t.xs.device)
    W.scatter_(1, top_i, torch.exp(-top_d / tau))
    W = 0.5 * (W + W.T)
    deg = W.sum(1).clamp_min(1e-12)
    S = W / torch.sqrt(deg[:, None] * deg[None, :])
    eye = torch.eye(ns, dtype=t.xs.dtype, device=t.xs.device)

    def nystrom_weights(xq):
        Dq = dist(xq, t.xs)
        td, ti = torch.topk(Dq, k, dim=1, largest=False)
        M = torch.zeros(len(xq), ns, dtype=xq.dtype, device=xq.device)
        w = torch.exp(-(td - td[:, :1]) / tau)
        M.scatter_(1, ti, w / w.sum(1, keepdim=True).clamp_min(1e-12))
        return M

    Mv, Mt = nystrom_weights(t.xv), nystrom_weights(t.xt)
    prior = (t.Ys.sum(0) + 0.5) / (ns + 0.5 * t.K)
    idx = np.random.default_rng(5).permutation(ns)
    folds = [torch.as_tensor(np.sort(idx[f::5]), dtype=torch.long) for f in range(5)]

    diff_s, diff_v, diff_t = [], [], []
    for al in (0.5, 0.9):
        A = eye - al * S
        F_full = torch.linalg.solve(A, (1.0 - al) * t.Ys)
        oof = torch.zeros_like(t.Ys)
        for held in folds:
            Y0 = t.Ys.clone()
            Y0[held] = 0.0
            oof[held] = torch.linalg.solve(A, (1.0 - al) * Y0)[held]
        diff_s.append(oof)
        diff_v.append(Mv @ F_full)
        diff_t.append(Mt @ F_full)

    def cols(a):
        def to_log(lst):
            out = []
            for P in lst:
                P = P.clamp_min(0.0)
                out.append(torch.log(((P + a * prior) / (P.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
            return torch.stack(out, 2)
        return to_log(diff_s), to_log(diff_v), to_log(diff_t)

    def F(a):
        return tuple(torch.cat([X, C], 2) for X, C in zip(t.F(a), cols(a)))
    return with_penalty(t, sslr.SSLR.level_penalty, " +ind-diffusion", F=F)


# ---------------------------------------------------------------- 605: Full-data ALO BMA

def _alo_loglik(z, y, C, Phi, K):
    """Exact leverage-corrected Approximate Leave-One-Out (ALO) log-likelihood on all N
    labelled examples using thin-SVD row-space Cholesky solves."""
    P = torch.softmax(z, -1)
    V = (P * (1.0 - P)).clamp_min(1e-12)
    r = Phi.shape[1]
    eye = torch.eye(r, dtype=Phi.dtype, device=Phi.device)
    H_diag = torch.empty_like(V)
    ks = [0] if K == 2 else list(range(K))
    for k in ks:
        vk = V[:, k]
        Hk = (Phi.T * vk[None, :]) @ Phi + (1.0 / C) * eye
        Lk = torch.linalg.cholesky(Hk)
        Wk = torch.linalg.solve_triangular(Lk, Phi.T, upper=False)
        H_diag[:, k] = (Wk * Wk).sum(0)
    if K == 2:
        H_diag[:, 1] = H_diag[:, 0]
    vh = (V * H_diag).clamp_max(0.99)
    Y_oh = torch.nn.functional.one_hot(y, K).to(P.dtype)
    z_alo = z + (H_diag / (1.0 - vh)) * (P - Y_oh)
    lp = torch.log_softmax(z_alo, -1)
    return float(lp[torch.arange(len(y)), y].sum())


@idea(605)
def alo_full_data_bma(t):
    """Full-data (100% stored + val, no held-out split) convex Sobolev SSLR + plain LR
    scored by exact Approximate Leave-One-Out (ALO) log-likelihood and combined by exact
    two-family full-grid BMA (a = 0.003, 48 SSLR + 21 LR)."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "ALO-BMA (single class)")]
    a = 0.003
    xa = torch.cat([t.xs, t.xv])
    ya = torch.cat([t.ys, t.yv])
    N = len(xa)
    Ya = torch.nn.functional.one_hot(ya, t.K).double()
    Fa = sslr.readings(xa, xa, Ya, LADDER, a, False, self_loo=True)
    Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)

    ones = torch.ones(N, 1, dtype=xa.dtype, device=xa.device)
    U_x, s_x, _ = torch.linalg.svd(torch.cat([xa, ones], 1), full_matrices=False)
    Phi = U_x * s_x[None, :]

    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    sob_grid = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]

    mlr = sslr.fit(xa, ya, None, lr_grid, False, t.K)
    msob = _fit_sobolev(xa, ya, Fa, sob_grid, t.K)

    with torch.no_grad():
        zl_a, zl_t = mlr(xa, None), mlr(t.xt, None)
        zs_a, zs_t = msob(xa, Fa), msob(t.xt, Ft)

        ll_lr = torch.tensor([_alo_loglik(zl_a[g], ya, lr_grid[g][0], Phi, t.K)
                              for g in range(len(lr_grid))])
        ll_sob = torch.tensor([_alo_loglik(zs_a[g], ya, sob_grid[g][0], Phi, t.K)
                               for g in range(len(sob_grid))])

        log_z_lr = float(torch.logsumexp(ll_lr, 0) - math.log(len(lr_grid)))
        log_z_sob = float(torch.logsumexp(ll_sob, 0) - math.log(len(sob_grid)))
        w_lr = torch.softmax(ll_lr, 0)
        w_sob = torch.softmax(ll_sob, 0)

        Pt_lr = torch.einsum("g,gnk->nk", w_lr, torch.softmax(zl_t, -1))
        Pt_sob = torch.einsum("g,gnk->nk", w_sob, torch.softmax(zs_t, -1))
        W = torch.softmax(torch.tensor([log_z_sob, log_z_lr]), 0)
        Pt = W[0] * Pt_sob + W[1] * Pt_lr

        alo_bits = float(-(torch.logsumexp(torch.tensor([log_z_sob, log_z_lr]), 0) - math.log(2.0)) / (N * sslr.LN2))
        tb = float(-torch.log2(Pt[torch.arange(len(t.yt)), t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
    return [(alo_bits, tb, acc, f"ALO-BMA w_sslr={float(W[0]):.3g}")]


# ---------------------------------------------------------------- 606 & 607: Scale-dependent whitening

def _scale_dep_readings(t, X_fit, mu, denom, eps_peak, a=0.003):
    """Build 16-level SSLR readings whose whitening strength couples to the scale axis τ_j:
        ε_j = max(ε_peak · (τ_j / τ*)², 1e-3),   τ* = 0.17 · d₁.
    Warm levels (τ_j >> τ*) stay isotropic (preserving global topic clusters); cold levels
    (τ_j << τ*) apply nullspace-safe active-subspace whitening (suppressing boilerplate).
    Each level's effective τ is rescaled by d₁^(j) / d₁_raw to keep neighbor counts aligned.
    """
    _, S, Vh = torch.linalg.svd(X_fit, full_matrices=False)
    lam = (S ** 2) / max(denom, 1)
    lbar = (lam.sum() / X_fit.shape[1]).clamp_min(1e-12)
    lam_norm = lam / lbar

    d1_raw = max(d1_median(t), 1e-4)
    tau_star = 0.17 * d1_raw
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)

    Zs, Zv, Zt = t.xs - mu, t.xv - mu, t.xt - mu
    Ps, Pv, Pt = Zs @ Vh.T, Zv @ Vh.T, Zt @ Vh.T

    fs_list, fv_list, ft_list = [], [], []
    for tau in LADDER:
        eps_j = max(eps_peak * (float(tau) / tau_star) ** 2, 1e-3)
        g_act = (lam_norm + eps_j) ** (-0.5)
        g_null = (1.0 + eps_j) ** (-0.5)
        dg = g_act - g_null

        ws = unit(g_null * Zs + (Ps * dg) @ Vh)
        wv = unit(g_null * Zv + (Pv * dg) @ Vh)
        wt = unit(g_null * Zt + (Pt * dg) @ Vh)

        Ds = dist(ws, ws)
        Ds_loo = Ds.clone()
        Ds_loo.fill_diagonal_(float("inf"))
        d1_j = max(float(Ds_loo.min(1).values.median()), 1e-4)
        tau_eff = float(tau) * (d1_j / d1_raw)

        for D, loo, out in ((Ds, True, fs_list), (dist(wv, ws), False, fv_list),
                            (dist(wt, ws), False, ft_list)):
            w = torch.exp(-D / tau_eff)
            if loo:
                w.fill_diagonal_(0.0)
            pr = sslr.loo_prior(t.Ys) if loo else prior
            p = (w @ t.Ys + a * pr) / (w.sum(1, keepdim=True) + a)
            out.append(torch.log(p.clamp_min(1e-12)))

    return torch.stack(fs_list, 2), torch.stack(fv_list, 2), torch.stack(ft_list, 2)


def _run_scale_dep_whitening(t, within_class=False):
    if t.K < 2:
        return ref_cands(t)
    a = 0.003
    mu = t.xs.mean(0)
    if within_class:
        mu_k = (t.Ys.T @ t.xs) / t.Ys.sum(0)[:, None].clamp_min(1.0)
        X_fit, denom, tag = t.xs - mu_k[t.ys], len(t.xs) - t.K, "sdep-Σ_W"
    else:
        X_fit, denom, tag = t.xs - mu, len(t.xs) - 1, "sdep-Σ"

    cand, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} {tag}(ε=∞)", coef="shared")
    for eps_peak in (0.3, 1.0):
        Fs, Fv, Ft = _scale_dep_readings(t, X_fit, mu, denom, eps_peak, a=a)
        c, _ = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g} {tag}(ε*={eps_peak:g})", coef="shared")
        cand += c
    return cand


@idea(606)
def scale_dep_whitening_total(t):
    """Scale-dependent whitening SSLR (total Σ): warm levels stay isotropic, cold levels
    apply active-subspace whitening with ε_j = ε_peak·(τ_j/τ*)² (a = 0.003, nests ref)."""
    return _run_scale_dep_whitening(t, within_class=False)


@idea(607)
def scale_dep_whitening_within(t):
    """Scale-dependent whitening SSLR (within-class Σ_W): warm levels stay isotropic, cold
    levels whiten within-class nuisance variance while keeping between-class topic axes sharp."""
    return _run_scale_dep_whitening(t, within_class=True)
