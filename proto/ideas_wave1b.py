"""Wave 1B Track A prototypes from FurtherImprovementThoughts.md (Parts IV–VI) &
research/experiment_roadmap.md §6 (ideas 608–614):

  608  Coifman–Lafon α-anisotropic normalization (α ∈ {0.5, 1.0}) + Sinkhorn bistochastic kernel
  609  Entropy-Matched (N_eff) Universal Scale-Space Ladder (zero-param perplexity matching)
  610  Pullback Fisher–Rao Metric Bank (5-fold OOF LR arc-length blended with chordal distance)
  611  Tweedie Denoising Residual Bank (x - x̂(τ) local manifold deviation bank)
  612  Tempered q-Logarithm (α-geodesic / Tsallis ln_q) Readings (q ∈ {0.85, 0.92, 0.97, 1.0})
  613  Poincaré Hyperbolic Bank (ℍ^d_c, c ∈ {0.2, 0.8, 2.0}) + Gromov δ-hyperbolicity tag
  614  Unsupervised 2-Step Forman–Ricci Flow Inductive Diffusion Bank (Nyström extension)

All seven ideas are strictly inductive (zero access to test inputs during fitting or graph
construction), add 0–1 structural parameters, guard K < 2 and duplicate/nullspace edge cases,
and preserve exact leave-one-out self-exclusion on stored training queries.
"""
import math

import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, fit_score, idea, ref_cands, with_penalty
from ideas_s4 import d1_median, peak_index
from ideas_x import bank, unit


# ---------------------------------------------------------------- 608: Coifman–Lafon & Sinkhorn

def _aniso_readings(t, Ds, Dv, Dt, a, mode, alpha=1.0):
    """Build 16-level readings with Coifman–Lafon source-density normalization (α ∈ {0.5, 1.0})
    or 5-step symmetric Sinkhorn bistochastic column scaling. Strictly inductive & LOO-safe."""
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    fs, fv, ft = [], [], []
    for tau in LADDER:
        tau_f = float(tau)
        Ks = torch.exp(-Ds / tau_f)                   # diagonal = 1 -> row sums >= 1
        if mode == "cl":
            q = Ks.sum(1).clamp_min(1.0)
            col_scale = (q.median() / q) ** alpha
        else:                                         # 10-step damped symmetric Sinkhorn (Knight 2008)
            v = torch.ones(len(t.xs), dtype=Ks.dtype, device=Ks.device)
            for _ in range(10):
                v = torch.sqrt(v / (Ks @ v).clamp_min(1e-12))
            col_scale = v / v.median().clamp_min(1e-12)

        for D, loo, out in ((Ds, True, fs), (Dv, False, fv), (Dt, False, ft)):
            w = torch.exp(-D / tau_f) * col_scale[None, :]
            if loo:
                w.fill_diagonal_(0.0)
            pr = sslr.loo_prior(t.Ys) if loo else prior
            p = (w @ t.Ys + a * pr) / (w.sum(1, keepdim=True) + a)
            out.append(torch.log(p.clamp_min(1e-12)))
    return torch.stack(fs, 2), torch.stack(fv, 2), torch.stack(ft, 2)


@idea(608)
def coifman_lafon_sinkhorn(t):
    """Coifman–Lafon α-anisotropic normalization (α ∈ {0.5, 1.0}, cancels 2⟨∇log ρ, ∇f⟩ hub
    drift) + 5-step Sinkhorn bistochastic kernel at a = 0.003 (nests unnormalized reference)."""
    if t.K < 2:
        return ref_cands(t)
    a = 0.003
    Ds, Dv, Dt = dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs)
    cand, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} CL(α=0)", coef="shared")
    for mode, alpha, label in (("cl", 0.5, "CL(α=0.5)"),
                               ("cl", 1.0, "CL(α=1)"),
                               ("sinkhorn", 1.0, "Sinkhorn")):
        Fs, Fv, Ft = _aniso_readings(t, Ds, Dv, Dt, a, mode, alpha)
        c, _ = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g} {label}", coef="shared")
        cand += c
    return cand


# ---------------------------------------------------------------- 609: Entropy-Matched (N_eff) Ladder

NEFF_LADDER = 1.5 * (400.0 / 1.5) ** (np.arange(16) / 15.0)


@torch.no_grad()
def _entropy_weights(D, target_H, loo=False, steps=16):
    """Solve H(softmax(-β D)) = target_H per row by vectorized bisection on log β ∈ [-7, 11.5].
    Strictly monotone, immune to duplicate distances (d = 0) and flat-variance stalls."""
    Dq = D.clone()
    if loo:
        Dq.fill_diagonal_(float("inf"))
    dmin = Dq.min(1, keepdim=True).values
    Ds = (Dq - dmin).clamp_min(0.0)
    nq = len(Dq)
    lo = torch.full((nq, 1), -7.0, dtype=D.dtype, device=D.device)
    hi = torch.full((nq, 1), 11.5, dtype=D.dtype, device=D.device)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        beta = torch.exp(mid)
        logits = -beta * Ds
        if loo:
            logits.fill_diagonal_(float("-inf"))
        logw = torch.log_softmax(logits, dim=1)
        w = torch.exp(logw)
        H = -(w * torch.where(w > 0, logw, torch.zeros_like(logw))).sum(1, keepdim=True)
        # H is decreasing in β: if H > target_H, increase β (raise lo); else lower hi.
        too_warm = H > target_H
        lo = torch.where(too_warm, mid, lo)
        hi = torch.where(too_warm, hi, mid)
    beta = torch.exp(0.5 * (lo + hi))
    logits = -beta * Ds
    if loo:
        logits.fill_diagonal_(float("-inf"))
    return torch.softmax(logits, dim=1)


def _neff_readings(t, Ds, Dv, Dt, a0):
    """16-level universal perplexity readings: p_kj(x) = (N_eff·(w_j Y_s)_k + a₀ π_k) / (N_eff + a₀)."""
    ns = len(t.xs)
    prior = (t.Ys.sum(0) + 0.5) / (ns + 0.5 * t.K)
    cap = max(1.05, 0.9 * (ns - 1))
    neffs = [min(float(n), cap) for n in NEFF_LADDER]
    fs, fv, ft = [], [], []
    for neff in neffs:
        th = math.log(neff)
        for D, loo, out in ((Ds, True, fs), (Dv, False, fv), (Dt, False, ft)):
            w = _entropy_weights(D, th, loo=loo)
            pr = sslr.loo_prior(t.Ys) if loo else prior
            p = (neff * (w @ t.Ys) + a0 * pr) / (neff + a0)
            out.append(torch.log(p.clamp_min(1e-12)))
    return torch.stack(fs, 2), torch.stack(fv, 2), torch.stack(ft, 2)


@idea(609)
def entropy_matched_ladder(t):
    """Entropy-Matched (N_eff) Universal Scale-Space Ladder: solves H(w(x; τ_j(x))) = ln N_eff,j
    per query (0 learned params; invariant to global scale, local density, and local d_int(x))."""
    if len(t.xs) < 4 or t.K < 2:
        return ref_cands(t)
    Ds, Dv, Dt = dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs)
    cand = []
    for a0 in (0.005, 0.02):
        Fs, Fv, Ft = _neff_readings(t, Ds, Dv, Dt, a0)
        c, _ = fit_score(t, Fs, Fv, Ft, GRID16, f" a0={a0:g} N_eff-ladder", coef="shared")
        cand += c
    return cand


# ---------------------------------------------------------------- 610: Pullback Fisher–Rao Metric Bank

def _fisher_rao_sq(p, q):
    """Exact squared Fisher–Rao spherical arc-length d_FR²(p, q) = (2 arccos Σ √(p_k q_k))²."""
    xi_p = torch.sqrt(p.clamp_min(1e-12))
    xi_q = torch.sqrt(q.clamp_min(1e-12))
    bc = (xi_p @ xi_q.T).clamp(0.0, 1.0)
    return (2.0 * torch.acos(bc)) ** 2


@idea(610)
def pullback_fisher_rao_bank(t):
    """Pullback Fisher–Rao Metric Bank (1 scalar β, 0 learned metric weights): blends chordal
    distance with exact Fisher–Rao arc-length on 5-fold OOF LR probabilities."""
    if len(t.xs) < 6 or t.K < 2:
        return ref_cands(t)
    a = 0.003
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    mlr = sslr.fit(t.xs, t.ys, None, lr_grid, False, t.K)
    vs = sslr.score(mlr, t.xv, None, t.yv, False)
    best_g = int(np.argmin([v[0] for v in vs]))
    C_best = sslr.CS_FINE[best_g]
    with torch.no_grad():
        pv_lr = torch.softmax(mlr(t.xv, None)[best_g], -1)
        pt_lr = torch.softmax(mlr(t.xt, None)[best_g], -1)

    ns = len(t.xs)
    ps_lr = torch.zeros(ns, t.K, dtype=t.xs.dtype, device=t.xs.device)
    idx = np.random.default_rng(13).permutation(ns)
    for f in range(5):
        held = torch.as_tensor(np.sort(idx[f::5]), dtype=torch.long)
        keep = torch.as_tensor(np.setdiff1d(idx, idx[f::5]), dtype=torch.long)
        mf = sslr.fit(t.xs[keep], t.ys[keep], None, [(C_best, None, 0.0)], False, t.K)
        with torch.no_grad():
            ps_lr[held] = torch.softmax(mf(t.xs[held], None)[0], -1)

    Ds_c, Dv_c, Dt_c = dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs)
    Ds_f = _fisher_rao_sq(ps_lr, ps_lr)
    Dv_f = _fisher_rao_sq(pv_lr, ps_lr)
    Dt_f = _fisher_rao_sq(pt_lr, ps_lr)

    med_c = float(Ds_c.median().clamp_min(1e-4))
    med_f = float(Ds_f.median().clamp_min(1e-4))
    scale = med_c / med_f

    own = t.F(a)
    cand, _ = fit_score(t, *own, GRID16, f" a={a:g} FR(β=0)", coef="shared")
    for beta in (0.25, 0.5, 0.75):
        D_pull = ((1.0 - beta) * Ds_c + beta * scale * Ds_f,
                  (1.0 - beta) * Dv_c + beta * scale * Dv_f,
                  (1.0 - beta) * Dt_c + beta * scale * Dt_f)
        B = bank(t, D_pull, a)
        Fcat = tuple(torch.cat([own[i], B[i]], 2) for i in range(3))
        c, _ = fit_score(t, *Fcat, GRID16, f" a={a:g} +FR(β={beta:g})", coef="shared")
        cand += c
    return cand


# ---------------------------------------------------------------- 611: Tweedie Denoising Residual Bank

@idea(611)
def tweedie_residual_bank(t):
    """Tweedie Denoising Residual Bank (0 learned params): forms zero-training manifold
    expectation x̂(τ) = Σ w_i(x; τ) x_i (LOO on stored points) and adds a 16-level reading
    bank on unit-normalized local deviations r(x; τ) = unit(x - x̂(τ)) next to dense readings."""
    if len(t.xs) < 4 or t.K < 2:
        return ref_cands(t)
    a = 0.003
    d1 = max(d1_median(t), 1e-4)
    Ds, Dv, Dt = dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs)
    own = t.F(a)
    cand, _ = fit_score(t, *own, GRID16, f" a={a:g} Tweedie(off)", coef="shared")

    for mult in (0.17, 0.5):
        tau = mult * d1
        res = []
        for xq, Dq, loo in ((t.xs, Ds, True), (t.xv, Dv, False), (t.xt, Dt, False)):
            logits = -Dq / tau
            if loo:
                logits = logits.clone()
                logits.fill_diagonal_(float("-inf"))
            w = torch.softmax(logits, dim=1)
            xhat = w @ t.xs
            res.append(unit(xq - xhat))
        rs, rv, rt = res
        D_res = (dist(rs, rs), dist(rv, rs), dist(rt, rs))
        B = bank(t, D_res, a)
        Fcat = tuple(torch.cat([own[i], B[i]], 2) for i in range(3))
        c, _ = fit_score(t, *Fcat, GRID16, f" a={a:g} +Tweedie(τ={mult:g}d1)", coef="shared")
        cand += c
    return cand


# ---------------------------------------------------------------- 612: Tempered q-Logarithm Reading

def _q_log(F_log, q):
    """Tsallis q-logarithm ln_q(p) = (p^(1-q) - 1) / (1 - q) from log p (q = 1 -> log p)."""
    if abs(q - 1.0) < 1e-9:
        return F_log
    p = torch.exp(F_log).clamp_min(1e-12)
    return (p.pow(1.0 - q) - 1.0) / (1.0 - q)


@idea(612)
def tempered_q_log(t):
    """Tempered q-Logarithm (Amari α-geodesic / Tsallis ln_q) readings for q ∈ {0.85, 0.92,
    0.97, 1.0} at a = 0.003 (nests exact log-space reference q = 1.0)."""
    if t.K < 2:
        return ref_cands(t)
    a = 0.003
    Fs0, Fv0, Ft0 = t.F(a)
    cand = []
    for q in (1.0, 0.97, 0.92, 0.85):
        c, _ = fit_score(t, _q_log(Fs0, q), _q_log(Fv0, q), _q_log(Ft0, q),
                         GRID16, f" a={a:g} q={q:g}", coef="shared")
        cand += c
    return cand


# ---------------------------------------------------------------- 613: Poincaré Hyperbolic Bank + Gromov δ

@torch.no_grad()
def gromov_delta(Ds, n_samples=256):
    """Normalized 4-point Gromov δ-hyperbolicity ratio (δ / diam ∈ [0, 0.5]; smaller = more tree-like)."""
    ns = len(Ds)
    if ns < 4:
        return 0.0
    D = torch.sqrt(Ds.clamp_min(0.0))
    diam = float(D.max())
    if diam < 1e-12:
        return 0.0
    rng = np.random.default_rng(7)
    idx = rng.integers(0, ns, size=(n_samples, 4))
    i, j, k, l = (torch.as_tensor(idx[:, m], dtype=torch.long, device=D.device) for m in range(4))
    s1 = D[i, j] + D[k, l]
    s2 = D[i, k] + D[j, l]
    s3 = D[i, l] + D[j, k]
    S = torch.sort(torch.stack([s1, s2, s3], 1), dim=1).values
    delta = 0.5 * float((S[:, 2] - S[:, 1]).max())
    return delta / diam


def _poincare_exp0(v, c):
    """Exponential map at the origin into the Poincaré ball 𝔹^d_c of curvature -c < 0."""
    sc = math.sqrt(c)
    nr = v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.tanh(sc * nr) * (v / (sc * nr))


def _poincare_dist_sq(u, v, c):
    """Exact squared hyperbolic distance d_ℍ²(u, v) in 𝔹^d_c."""
    sq_diff = (torch.cdist(u, v) ** 2).clamp_min(0.0)
    du = (1.0 - c * (u * u).sum(1, keepdim=True)).clamp_min(1e-6)
    dv = (1.0 - c * (v * v).sum(1, keepdim=True)).clamp_min(1e-6)
    arg = 1.0 + (2.0 * c * sq_diff) / (du * dv.T)
    d = torch.acosh(arg.clamp_min(1.0)) / math.sqrt(c)
    return d * d


@idea(613)
def poincare_hyperbolic_bank(t):
    """Poincaré Hyperbolic Bank (ℍ^d_c, c ∈ {0.2, 0.8, 2.0}) at a = 0.003 (nests Euclidean c = 0),
    logging each task's 4-point Gromov δ-hyperbolicity ratio in the candidate tag."""
    if len(t.xs) < 4 or t.K < 2:
        return ref_cands(t)
    a = 0.003
    delta = gromov_delta(dist(t.xs, t.xs))
    mu = t.xs.mean(0)
    vs0, vv0, vt0 = t.xs - mu, t.xv - mu, t.xt - mu
    s0 = float(vs0.norm(dim=1).median().clamp_min(1e-6))
    vs, vv, vt = vs0 / s0, vv0 / s0, vt0 / s0

    cand, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} H(c=0,δ={delta:.3f})", coef="shared")
    for curv in (0.2, 0.8, 2.0):
        us, uv, ut = _poincare_exp0(vs, curv), _poincare_exp0(vv, curv), _poincare_exp0(vt, curv)
        D_h = (_poincare_dist_sq(us, us, curv),
               _poincare_dist_sq(uv, us, curv),
               _poincare_dist_sq(ut, us, curv))
        B = bank(t, D_h, a)
        c, _ = fit_score(t, *B, GRID16, f" a={a:g} H(c={curv:g},δ={delta:.3f})", coef="shared")
        cand += c
    return cand


# ---------------------------------------------------------------- 614: 2-Step Forman–Ricci Flow Bank

@idea(614)
def forman_ricci_flow_bank(t):
    """Unsupervised 2-step augmented Forman–Ricci curvature flow on the stored k-NN graph
    (κ_F(i,j) = 4 - deg_i - deg_j + 3·triangles_ij), followed by strictly inductive Nyström
    multi-hop diffusion (Track A counterpart to 234 with Ricci-deformed edge weights)."""
    ns = len(t.xs)
    if ns < 6 or t.K < 2:
        return ref_cands(t)
    tau = LADDER[peak_index(t)]
    k = min(10, ns - 1)
    Ds0 = dist(t.xs, t.xs)
    D_cur = Ds0.clone()
    D_cur.fill_diagonal_(float("inf"))

    # 2 unsupervised steps of augmented Forman–Ricci flow on stored edges only
    eta = 0.35
    for _ in range(2):
        _, top_i = torch.topk(D_cur, k, dim=1, largest=False)
        A = torch.zeros(ns, ns, dtype=t.xs.dtype, device=t.xs.device)
        A.scatter_(1, top_i, 1.0)
        A = ((A + A.T) > 0).to(t.xs.dtype)
        A.fill_diagonal_(0.0)
        deg = A.sum(1)
        tri = A @ A
        kappa = (4.0 - deg[:, None] - deg[None, :] + 3.0 * tri) * A
        kmax = kappa.abs().max().clamp_min(1e-9)
        kn = kappa / kmax                             # dimensionless in [-1, 1]
        # Positive curvature (cluster interior) shrinks edge; negative (bridge) stretches edge.
        scale = torch.where(A > 0, torch.exp(-eta * kn), torch.ones_like(D_cur))
        D_cur = D_cur * scale

    top_d, top_i = torch.topk(D_cur, k, dim=1, largest=False)
    W = torch.zeros(ns, ns, dtype=t.xs.dtype, device=t.xs.device)
    W.scatter_(1, top_i, torch.exp(-top_d / tau))
    W = 0.5 * (W + W.T)
    deg_w = W.sum(1).clamp_min(1e-12)
    S = W / torch.sqrt(deg_w[:, None] * deg_w[None, :])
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
        A_sys = eye - al * S
        F_full = torch.linalg.solve(A_sys, (1.0 - al) * t.Ys)
        oof = torch.zeros_like(t.Ys)
        for held in folds:
            Y0 = t.Ys.clone()
            Y0[held] = 0.0
            oof[held] = torch.linalg.solve(A_sys, (1.0 - al) * Y0)[held]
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
    return with_penalty(t, sslr.SSLR.level_penalty, " +ricci-flow", F=F)
