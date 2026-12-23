"""Wave 2A Track A prototypes motivated by Wave 1A live results (ideas 6050, 6020, 615):

  6050  Exact stratified 5-fold CV full-data two-family BMA (Dense Sobolev SSLR + LR, a=0.003)
        — fixes 605's 1-step Newton ALO breakdown at linear separation (C=1000) while keeping
        100% full-data (stored + val) fitting and exact LOO for W, c, and memory readings.
  6020  Exact hierarchical τ=1 full-grid BMA over 602's active-subspace Σ/Σ_W whitening
        transforms + plain LR (a=0.003) — eliminates 602's argmin C=1000 convergence tax
        while preserving its -0.2522 (5/5) Diversity breakthrough.
  615   Single-Encoder Track A Champion (Wave 2A): exact stratified 5-fold CV full-data
        4-family hierarchical BMA over {LR, Dense Sobolev SSLR, Active-Subspace Σ_W Whitened
        Sobolev SSLR, Active-Subspace Total-Σ Whitened Sobolev SSLR} at a=0.003.

All three ideas are strictly inductive (zero test access during fitting, whitening, or CV),
use only the task's own frozen embeddings (Track A), and guard K < 2 and small-N edge cases.
"""
import math

import numpy as np
import torch

import sslr
from ideas import GRID16, LADDER, dist, idea
from ideas_next import _active_whiten, _fit_sobolev
from ideas_x import unit


def _stratified_folds(y_np, n_folds=5, seed=13):
    """Deterministic stratified K-fold split (works even when rare classes have < n_folds rows)."""
    n = len(y_np)
    k = min(n_folds, n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    order = perm[np.argsort(y_np[perm], kind="mergesort")]
    return [np.sort(order[f::k]) for f in range(k)]


def _family_bma_from_ll(ll_g):
    """Exact τ=1 uniform-prior BMA log-evidence and posterior weights from per-setting log-lik."""
    log_z = float(torch.logsumexp(ll_g, 0) - math.log(len(ll_g)))
    w = torch.softmax(ll_g, 0)
    return log_z, w


def _active_subset(w, grid, thresh=1e-4):
    """Indices and renormalized weights of settings carrying >= thresh posterior mass."""
    idx = [g for g in range(len(grid)) if float(w[g]) >= thresh]
    if not idx:
        idx = [int(torch.argmax(w))]
    w_act = w[idx]
    w_act = w_act / w_act.sum().clamp_min(1e-12)
    return idx, w_act, [grid[g] for g in idx]


def _whiten_fold(kind, x_tr, y_tr, Y_tr, x_va, K, eps, gam):
    """Fit active-subspace total (Σ) or within-class (Σ_W) whitening strictly on x_tr."""
    mu = x_tr.mean(0)
    if kind == "lda":
        mu_k = (Y_tr.T @ x_tr) / Y_tr.sum(0)[:, None].clamp_min(1.0)
        X_fit, denom = x_tr - mu_k[y_tr], len(x_tr) - K
    else:
        X_fit, denom = x_tr - mu, len(x_tr) - 1
    ws, wv, _ = _active_whiten(X_fit, mu, x_tr, x_va, x_va[:1], eps, gam, denom)
    return ws, wv


# ---------------------------------------------------------------- 6020: Active-LDA Whitening BMA

@idea(6020)
def active_lda_whitening_bma(t):
    """Exact hierarchical τ=1 full-grid BMA over 602's active-subspace total/Σ_W whitening
    geometries (unwhitened + 3 total + 2 LDA) + plain LR on stored/val (a = 0.003)."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "Active-LDA-BMA (single class)")]
    a = 0.003
    xs0, xv0, xt0 = t.xs, t.xv, t.xt
    mu = xs0.mean(0)
    Xc = xs0 - mu
    mu_k = (t.Ys.T @ xs0) / t.Ys.sum(0)[:, None].clamp_min(1.0)
    Xw = xs0 - mu_k[t.ys]
    iv = torch.arange(len(t.yv), device=xs0.device)
    it = torch.arange(len(t.yt), device=xs0.device)

    fams = []

    def add_family(name, zv, zt):
        lpv = torch.log_softmax(zv, -1)
        ll = lpv[:, iv, t.yv].sum(1)
        log_z, w = _family_bma_from_ll(ll)
        Pv = torch.einsum("g,gnk->nk", w, torch.softmax(zv, -1))
        Pt = torch.einsum("g,gnk->nk", w, torch.softmax(zt, -1))
        fams.append((name, log_z, Pv, Pt))

    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    mlr = sslr.fit(xs0, t.ys, None, lr_grid, False, t.K)
    with torch.no_grad():
        add_family("LR", mlr(xv0, None), mlr(xt0, None))

    Fs0, Fv0, Ft0 = t.F(a)
    m0 = sslr.fit(xs0, t.ys, Fs0, GRID16, False, t.K, coef="shared")
    with torch.no_grad():
        add_family("dense", m0(xv0, Fv0), m0(xt0, Ft0))

    configs = [
        ("tot(.1,.5)", Xc, len(xs0) - 1, 0.1, 0.5),
        ("tot(.3,.5)", Xc, len(xs0) - 1, 0.3, 0.5),
        ("tot(.1,.25)", Xc, len(xs0) - 1, 0.1, 0.25),
        ("lda(.1,.5)", Xw, len(xs0) - t.K, 0.1, 0.5),
        ("lda(.3,.5)", Xw, len(xs0) - t.K, 0.3, 0.5),
    ]
    for name, Xf, denom, eps, gam in configs:
        ws, wv, wt = _active_whiten(Xf, mu, xs0, xv0, xt0, eps, gam, denom)
        Fs = sslr.readings(ws, ws, t.Ys, LADDER, a, False, self_loo=True)
        Fv = sslr.readings(wv, ws, t.Ys, LADDER, a, False)
        Ft = sslr.readings(wt, ws, t.Ys, LADDER, a, False)
        m = sslr.fit(ws, t.ys, Fs, GRID16, False, t.K, coef="shared")
        with torch.no_grad():
            add_family(name, m(wv, Fv), m(wt, Ft))

    with torch.no_grad():
        lz = torch.tensor([f[1] for f in fams], dtype=xs0.dtype, device=xs0.device)
        W = torch.softmax(lz, 0)
        Pv = sum(w * f[2] for w, f in zip(W, fams))
        Pt = sum(w * f[3] for w, f in zip(W, fams))
        vb = float(-torch.log2(Pv[iv, t.yv].clamp_min(1e-12)).mean())
        tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        top = sorted(zip(W.tolist(), [f[0] for f in fams]), reverse=True)[:3]
        wt = ",".join(f"{nm}:{w:.2f}" for w, nm in top)
    return [(vb, tb, acc, f"Active-LDA-BMA [{wt}]")]


# ---------------------------------------------------------------- 6050 & 615: Exact 5-fold CV Full-Data BMA

def _run_cv5_full_data_bma(t, include_whitening=False):
    if t.K < 2:
        label = "CV5-TrackA-Champ" if include_whitening else "CV5-Full-BMA"
        return [(0.0, 0.0, 1.0, f"{label} (single class)")]
    a = 0.003
    xa = torch.cat([t.xs, t.xv])
    ya = torch.cat([t.ys, t.yv])
    N = len(xa)
    dev, dt = xa.device, xa.dtype
    folds = _stratified_folds(ya.detach().cpu().numpy(), n_folds=5, seed=13)
    all_idx = np.arange(N)

    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    sob_grid = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]
    whi_grid = [(C, Cu, 4.0) for C in sslr.CS_READ_LOW for Cu in sslr.CU]

    ll_lr = torch.zeros(len(lr_grid), dtype=dt, device=dev)
    ll_sob = torch.zeros(len(sob_grid), dtype=dt, device=dev)
    whi_specs = [
        ("lda", "lda", 0.1, 0.5),
        ("tot", "tot", 0.1, 0.25),
    ] if include_whitening else []
    ll_whi = {nm: torch.zeros(len(whi_grid), dtype=dt, device=dev) for nm, *_ in whi_specs}

    for held_np in folds:
        keep_np = np.setdiff1d(all_idx, held_np, assume_unique=True)
        if len(keep_np) < 2 or len(held_np) == 0:
            continue
        keep = torch.as_tensor(keep_np, dtype=torch.long, device=dev)
        held = torch.as_tensor(held_np, dtype=torch.long, device=dev)
        xk, yk = xa[keep], ya[keep]
        xh, yh = xa[held], ya[held]
        Yk = torch.nn.functional.one_hot(yk, t.K).to(dt)
        ih = torch.arange(len(yh), device=dev)

        mlr = sslr.fit(xk, yk, None, lr_grid, False, t.K)
        with torch.no_grad():
            ll_lr += torch.log_softmax(mlr(xh, None), -1)[:, ih, yh].sum(1)

        Fk = sslr.readings(xk, xk, Yk, LADDER, a, False, self_loo=True)
        Fh = sslr.readings(xh, xk, Yk, LADDER, a, False)
        msob = _fit_sobolev(xk, yk, Fk, sob_grid, t.K)
        with torch.no_grad():
            ll_sob += torch.log_softmax(msob(xh, Fh), -1)[:, ih, yh].sum(1)

        for nm, kind, eps, gam in whi_specs:
            wk, wh = _whiten_fold(kind, xk, yk, Yk, xh, t.K, eps, gam)
            Fwk = sslr.readings(wk, wk, Yk, LADDER, a, False, self_loo=True)
            Fwh = sslr.readings(wh, wk, Yk, LADDER, a, False)
            mw = _fit_sobolev(wk, yk, Fwk, whi_grid, t.K)
            with torch.no_grad():
                ll_whi[nm] += torch.log_softmax(mw(wh, Fwh), -1)[:, ih, yh].sum(1)

    fam_names = ["dense", "LR"] + [nm for nm, *_ in whi_specs]
    lz_sob, w_sob = _family_bma_from_ll(ll_sob)
    lz_lr, w_lr = _family_bma_from_ll(ll_lr)
    fam_lz = [lz_sob, lz_lr]
    whi_bma = {}
    for nm, *_ in whi_specs:
        lzw, ww = _family_bma_from_ll(ll_whi[nm])
        fam_lz.append(lzw)
        whi_bma[nm] = ww

    lz_t = torch.tensor(fam_lz, dtype=dt, device=dev)
    W_fam = torch.softmax(lz_t, 0)

    # Full-data (100% stored + val) refit of only active posterior settings (>= 1e-4)
    Ya = torch.nn.functional.one_hot(ya, t.K).to(dt)
    Pt_num = torch.zeros(len(t.yt), t.K, dtype=dt, device=dev)
    w_used = 0.0

    if float(W_fam[0]) >= 1e-4:
        _, w_act, g_act = _active_subset(w_sob, sob_grid)
        Fa = sslr.readings(xa, xa, Ya, LADDER, a, False, self_loo=True)
        Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)
        msob_f = _fit_sobolev(xa, ya, Fa, g_act, t.K)
        with torch.no_grad():
            Pt_num += W_fam[0] * torch.einsum("g,gnk->nk", w_act, torch.softmax(msob_f(t.xt, Ft), -1))
        w_used += float(W_fam[0])

    if float(W_fam[1]) >= 1e-4:
        _, w_act, g_act = _active_subset(w_lr, lr_grid)
        mlr_f = sslr.fit(xa, ya, None, g_act, False, t.K)
        with torch.no_grad():
            Pt_num += W_fam[1] * torch.einsum("g,gnk->nk", w_act, torch.softmax(mlr_f(t.xt, None), -1))
        w_used += float(W_fam[1])

    for j, (nm, kind, eps, gam) in enumerate(whi_specs):
        wf = W_fam[2 + j]
        if float(wf) < 1e-4:
            continue
        _, w_act, g_act = _active_subset(whi_bma[nm], whi_grid)
        wa, wt_e = _whiten_fold(kind, xa, ya, Ya, t.xt, t.K, eps, gam)
        Fwa = sslr.readings(wa, wa, Ya, LADDER, a, False, self_loo=True)
        Fwt = sslr.readings(wt_e, wa, Ya, LADDER, a, False)
        mw_f = _fit_sobolev(wa, ya, Fwa, g_act, t.K)
        with torch.no_grad():
            Pt_num += wf * torch.einsum("g,gnk->nk", w_act, torch.softmax(mw_f(wt_e, Fwt), -1))
        w_used += float(wf)

    with torch.no_grad():
        Pt = Pt_num / max(w_used, 1e-12)
        it = torch.arange(len(t.yt), device=dev)
        cv_bits = float(-(torch.logsumexp(lz_t, 0) - math.log(len(fam_names))) / (N * sslr.LN2))
        tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        wt_str = ",".join(f"{nm}:{float(w):.2f}" for nm, w in zip(fam_names, W_fam))
    label = "CV5-TrackA-Champ" if include_whitening else "CV5-Full-BMA"
    return [(cv_bits, tb, acc, f"{label} [{wt_str}]")]


@idea(6050)
def cv5_full_data_bma(t):
    """Exact stratified 5-fold CV full-data (stored + val) two-family BMA (Dense Sobolev SSLR
    + LR, a = 0.003): separation-proof exact counterpart to 605 ALO."""
    return _run_cv5_full_data_bma(t, include_whitening=False)


@idea(615)
def cv5_full_data_whitened_bma(t):
    """Single-Encoder Track A Champion (Wave 2A): exact stratified 5-fold CV full-data
    4-family BMA over {Dense Sobolev SSLR, LR, Active-Subspace Σ_W, Active-Subspace Total-Σ}."""
    return _run_cv5_full_data_bma(t, include_whitening=True)


# ---------------------------------------------------------------- 6151: Hybrid Scale-Dep Whitening + Whitened W CV5 BMA

def _scale_dep_whitened_pair(x_tr, y_tr, Y_tr, x_ev, K, kind, eps_peak=0.3, a=0.003):
    """Strictly fold-local hybrid scale-dependent whitening:
    - Each of the 16 SSLR reading levels j gets its own scale-coupled whitening
      ε_j = max(ε_peak · (τ_j / τ*)², 1e-3) with τ* = 0.17 · d1_raw and rescaled τ_eff,j.
    - The linear head W receives active-subspace whitened embeddings from the same thin SVD
      (gam = 0.5 for Σ_W, 0.25 for Total-Σ, ε = 0.1), eliminating the unwhitened-W bottleneck
      observed in 606/607.
    """
    mu = x_tr.mean(0)
    if kind == "lda":
        mu_k = (Y_tr.T @ x_tr) / Y_tr.sum(0)[:, None].clamp_min(1.0)
        X_fit, denom, gam = x_tr - mu_k[y_tr], len(x_tr) - K, 0.5
    else:
        X_fit, denom, gam = x_tr - mu, len(x_tr) - 1, 0.25

    _, S, Vh = torch.linalg.svd(X_fit, full_matrices=False)
    lam = (S ** 2) / max(denom, 1)
    lbar = (lam.sum() / X_fit.shape[1]).clamp_min(1e-12)
    lam_norm = lam / lbar

    Ds_raw = dist(x_tr, x_tr)
    Ds_raw.fill_diagonal_(float("inf"))
    d1_raw = max(float(Ds_raw.min(1).values.median()), 1e-4)
    tau_star = 0.17 * d1_raw
    prior = (Y_tr.sum(0) + 0.5) / (len(Y_tr) + 0.5 * K)

    Zs, Ze = x_tr - mu, x_ev - mu
    Ps, Pe = Zs @ Vh.T, Ze @ Vh.T

    # Linear-head active-subspace whitened embeddings (reuses the same thin SVD)
    gh_act = (lam + 0.1 * lbar) ** (-gam)
    gh_null = lbar ** (-gam)
    dgh = gh_act - gh_null
    w_tr_head = unit(gh_null * Zs + (Ps * dgh) @ Vh)
    w_ev_head = unit(gh_null * Ze + (Pe * dgh) @ Vh)

    ftr_list, fev_list = [], []
    for tau in LADDER:
        eps_j = max(eps_peak * (float(tau) / tau_star) ** 2, 1e-3)
        g_act = (lam_norm + eps_j) ** (-0.5)
        g_null = (1.0 + eps_j) ** (-0.5)
        dg = g_act - g_null

        ws = unit(g_null * Zs + (Ps * dg) @ Vh)
        we = unit(g_null * Ze + (Pe * dg) @ Vh)

        Ds = dist(ws, ws)
        Ds_loo = Ds.clone()
        Ds_loo.fill_diagonal_(float("inf"))
        d1_j = max(float(Ds_loo.min(1).values.median()), 1e-4)
        tau_eff = float(tau) * (d1_j / d1_raw)

        w_tr = torch.exp(-Ds / tau_eff)
        w_tr.fill_diagonal_(0.0)
        p_tr = (w_tr @ Y_tr + a * sslr.loo_prior(Y_tr)) / (w_tr.sum(1, keepdim=True) + a)
        ftr_list.append(torch.log(p_tr.clamp_min(1e-12)))

        w_ev = torch.exp(-dist(we, ws) / tau_eff)
        p_ev = (w_ev @ Y_tr + a * prior) / (w_ev.sum(1, keepdim=True) + a)
        fev_list.append(torch.log(p_ev.clamp_min(1e-12)))

    return w_tr_head, w_ev_head, torch.stack(ftr_list, 2), torch.stack(fev_list, 2)


@idea(6151)
def cv5_scale_dep_whitened_bma(t):
    """Direct A/B test on 615: replaces uniform-whitening families with per-level scale-dependent
    whitening (ε_j ∝ (τ_j/τ*)²) paired with active-subspace whitened linear head W inside CV5
    full-data 4-family BMA ({Dense, LR, sdep-Σ_W+W, sdep-Total-Σ+W}, a = 0.003)."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "CV5-ScaleDep-Champ (single class)")]
    a = 0.003
    xa = torch.cat([t.xs, t.xv])
    ya = torch.cat([t.ys, t.yv])
    N = len(xa)
    dev, dt = xa.device, xa.dtype
    folds = _stratified_folds(ya.detach().cpu().numpy(), n_folds=5, seed=13)
    all_idx = np.arange(N)

    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    sob_grid = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]
    whi_grid = [(C, Cu, 4.0) for C in sslr.CS_READ_LOW for Cu in sslr.CU]

    ll_lr = torch.zeros(len(lr_grid), dtype=dt, device=dev)
    ll_sob = torch.zeros(len(sob_grid), dtype=dt, device=dev)
    sdep_specs = [("sdep-lda", "lda"), ("sdep-tot", "tot")]
    ll_sdep = {nm: torch.zeros(len(whi_grid), dtype=dt, device=dev) for nm, _ in sdep_specs}

    for held_np in folds:
        keep_np = np.setdiff1d(all_idx, held_np, assume_unique=True)
        if len(keep_np) < 2 or len(held_np) == 0:
            continue
        keep = torch.as_tensor(keep_np, dtype=torch.long, device=dev)
        held = torch.as_tensor(held_np, dtype=torch.long, device=dev)
        xk, yk = xa[keep], ya[keep]
        xh, yh = xa[held], ya[held]
        Yk = torch.nn.functional.one_hot(yk, t.K).to(dt)
        ih = torch.arange(len(yh), device=dev)

        mlr = sslr.fit(xk, yk, None, lr_grid, False, t.K)
        with torch.no_grad():
            ll_lr += torch.log_softmax(mlr(xh, None), -1)[:, ih, yh].sum(1)

        Fk = sslr.readings(xk, xk, Yk, LADDER, a, False, self_loo=True)
        Fh = sslr.readings(xh, xk, Yk, LADDER, a, False)
        msob = _fit_sobolev(xk, yk, Fk, sob_grid, t.K)
        with torch.no_grad():
            ll_sob += torch.log_softmax(msob(xh, Fh), -1)[:, ih, yh].sum(1)

        for nm, kind in sdep_specs:
            wk_h, wh_h, Fwk, Fwh = _scale_dep_whitened_pair(xk, yk, Yk, xh, t.K, kind, eps_peak=0.3, a=a)
            mw = _fit_sobolev(wk_h, yk, Fwk, whi_grid, t.K)
            with torch.no_grad():
                ll_sdep[nm] += torch.log_softmax(mw(wh_h, Fwh), -1)[:, ih, yh].sum(1)

    fam_names = ["dense", "LR"] + [nm for nm, _ in sdep_specs]
    lz_sob, w_sob = _family_bma_from_ll(ll_sob)
    lz_lr, w_lr = _family_bma_from_ll(ll_lr)
    fam_lz = [lz_sob, lz_lr]
    sdep_bma = {}
    for nm, _ in sdep_specs:
        lzw, ww = _family_bma_from_ll(ll_sdep[nm])
        fam_lz.append(lzw)
        sdep_bma[nm] = ww

    lz_t = torch.tensor(fam_lz, dtype=dt, device=dev)
    W_fam = torch.softmax(lz_t, 0)

    Ya = torch.nn.functional.one_hot(ya, t.K).to(dt)
    Pt_num = torch.zeros(len(t.yt), t.K, dtype=dt, device=dev)
    w_used = 0.0

    if float(W_fam[0]) >= 1e-4:
        _, w_act, g_act = _active_subset(w_sob, sob_grid)
        Fa = sslr.readings(xa, xa, Ya, LADDER, a, False, self_loo=True)
        Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)
        msob_f = _fit_sobolev(xa, ya, Fa, g_act, t.K)
        with torch.no_grad():
            Pt_num += W_fam[0] * torch.einsum("g,gnk->nk", w_act, torch.softmax(msob_f(t.xt, Ft), -1))
        w_used += float(W_fam[0])

    if float(W_fam[1]) >= 1e-4:
        _, w_act, g_act = _active_subset(w_lr, lr_grid)
        mlr_f = sslr.fit(xa, ya, None, g_act, False, t.K)
        with torch.no_grad():
            Pt_num += W_fam[1] * torch.einsum("g,gnk->nk", w_act, torch.softmax(mlr_f(t.xt, None), -1))
        w_used += float(W_fam[1])

    for j, (nm, kind) in enumerate(sdep_specs):
        wf = W_fam[2 + j]
        if float(wf) < 1e-4:
            continue
        _, w_act, g_act = _active_subset(sdep_bma[nm], whi_grid)
        wa_h, wt_h, Fwa, Fwt = _scale_dep_whitened_pair(xa, ya, Ya, t.xt, t.K, kind, eps_peak=0.3, a=a)
        mw_f = _fit_sobolev(wa_h, ya, Fwa, g_act, t.K)
        with torch.no_grad():
            Pt_num += wf * torch.einsum("g,gnk->nk", w_act, torch.softmax(mw_f(wt_h, Fwt), -1))
        w_used += float(wf)

    with torch.no_grad():
        Pt = Pt_num / max(w_used, 1e-12)
        it = torch.arange(len(t.yt), device=dev)
        cv_bits = float(-(torch.logsumexp(lz_t, 0) - math.log(len(fam_names))) / (N * sslr.LN2))
        tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        wt_str = ",".join(f"{nm}:{float(w):.2f}" for nm, w in zip(fam_names, W_fam))
    return [(cv_bits, tb, acc, f"CV5-ScaleDep-Champ [{wt_str}]")]


# ---------------------------------------------------------------- 6152: BMA Mathematician Upgrade (Pseudo-BMA+ & Bayesian Stacking)

@torch.no_grad()
def _pseudo_bma_plus_weights(L_mat, B=2000, seed=17):
    """Pseudo-BMA+ (Yao, Vehtari, Simpson & Gelman 2018): Bayesian Bootstrap over N per-example
    CV log-likelihoods L_mat of shape (G, N), propagating finite-sample CV uncertainty."""
    G, N = L_mat.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    R = torch.empty(B, N, dtype=torch.float64, device="cpu").exponential_(1.0, generator=gen)
    R = (R * (N / R.sum(1, keepdim=True))).to(dtype=L_mat.dtype, device=L_mat.device)
    S = R @ L_mat.T
    return torch.softmax(S, dim=1).mean(0)


@torch.no_grad()
def _dirichlet_stacking(P_fams, alpha_prior, n_iter=150):
    """Exact strictly concave Dirichlet-regularized Bayesian Stacking over M families on N OOF
    true-class probabilities P_fams of shape (M, N). Solves max_W Σ_i ln(Σ_m W_m P_mi) + Σ_m α_m ln W_m."""
    M, N = P_fams.shape
    alpha = torch.as_tensor(alpha_prior, dtype=P_fams.dtype, device=P_fams.device)
    W = alpha / alpha.sum()
    P_safe = P_fams.clamp_min(1e-12)
    denom = float(alpha.sum()) + N
    for _ in range(n_iter):
        num = W[:, None] * P_safe
        r = num / num.sum(0, keepdim=True).clamp_min(1e-12)
        W = (alpha + r.sum(1)) / denom
    return W


@idea(6152)
def cv5_bayesian_stacking_615(t):
    """BMA-theory upgrade of 615 (Yao, Vehtari, Simpson & Gelman 2018):
    - Within each family: Pseudo-BMA+ Bayesian Bootstrap (B=2000) over N per-example CV5 log-liks.
    - Across the 4 families {Dense, LR, Σ_W, Total-Σ}: M-open Bayesian Stacking with dilution-tree
      prior α = (0.5, 0.5, 0.25, 0.25) (1/3 Dense, 1/3 LR, 1/3 Whitened) on exact CV5 OOF probs."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "CV5-Stacking-Champ (single class)")]
    a = 0.003
    xa = torch.cat([t.xs, t.xv])
    ya = torch.cat([t.ys, t.yv])
    N = len(xa)
    dev, dt = xa.device, xa.dtype
    folds = _stratified_folds(ya.detach().cpu().numpy(), n_folds=5, seed=13)
    all_idx = np.arange(N)

    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    sob_grid = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]
    whi_grid = [(C, Cu, 4.0) for C in sslr.CS_READ_LOW for Cu in sslr.CU]

    L_lr = torch.zeros(len(lr_grid), N, dtype=dt, device=dev)
    L_sob = torch.zeros(len(sob_grid), N, dtype=dt, device=dev)
    whi_specs = [("lda", "lda", 0.1, 0.5), ("tot", "tot", 0.1, 0.25)]
    L_whi = {nm: torch.zeros(len(whi_grid), N, dtype=dt, device=dev) for nm, *_ in whi_specs}

    for held_np in folds:
        keep_np = np.setdiff1d(all_idx, held_np, assume_unique=True)
        if len(keep_np) < 2 or len(held_np) == 0:
            continue
        keep = torch.as_tensor(keep_np, dtype=torch.long, device=dev)
        held = torch.as_tensor(held_np, dtype=torch.long, device=dev)
        xk, yk = xa[keep], ya[keep]
        xh, yh = xa[held], ya[held]
        Yk = torch.nn.functional.one_hot(yk, t.K).to(dt)
        ih = torch.arange(len(yh), device=dev)

        mlr = sslr.fit(xk, yk, None, lr_grid, False, t.K)
        with torch.no_grad():
            L_lr[:, held] = torch.log_softmax(mlr(xh, None), -1)[:, ih, yh]

        Fk = sslr.readings(xk, xk, Yk, LADDER, a, False, self_loo=True)
        Fh = sslr.readings(xh, xk, Yk, LADDER, a, False)
        msob = _fit_sobolev(xk, yk, Fk, sob_grid, t.K)
        with torch.no_grad():
            L_sob[:, held] = torch.log_softmax(msob(xh, Fh), -1)[:, ih, yh]

        for nm, kind, eps, gam in whi_specs:
            wk, wh = _whiten_fold(kind, xk, yk, Yk, xh, t.K, eps, gam)
            Fwk = sslr.readings(wk, wk, Yk, LADDER, a, False, self_loo=True)
            Fwh = sslr.readings(wh, wk, Yk, LADDER, a, False)
            mw = _fit_sobolev(wk, yk, Fwk, whi_grid, t.K)
            with torch.no_grad():
                L_whi[nm][:, held] = torch.log_softmax(mw(wh, Fwh), -1)[:, ih, yh]

    w_sob = _pseudo_bma_plus_weights(L_sob, seed=17)
    w_lr = _pseudo_bma_plus_weights(L_lr, seed=19)
    w_whi = {nm: _pseudo_bma_plus_weights(L_whi[nm], seed=23 + j) for j, (nm, *_) in enumerate(whi_specs)}

    p_fams = [
        w_sob @ torch.exp(L_sob),
        w_lr @ torch.exp(L_lr),
    ] + [w_whi[nm] @ torch.exp(L_whi[nm]) for nm, *_ in whi_specs]
    P_fams = torch.stack(p_fams, 0)
    W_fam = _dirichlet_stacking(P_fams, alpha_prior=(0.5, 0.5, 0.25, 0.25))
    fam_names = ["dense", "LR"] + [nm for nm, *_ in whi_specs]

    Ya = torch.nn.functional.one_hot(ya, t.K).to(dt)
    Pt_num = torch.zeros(len(t.yt), t.K, dtype=dt, device=dev)
    w_used = 0.0

    if float(W_fam[0]) >= 1e-4:
        _, w_act, g_act = _active_subset(w_sob, sob_grid)
        Fa = sslr.readings(xa, xa, Ya, LADDER, a, False, self_loo=True)
        Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)
        msob_f = _fit_sobolev(xa, ya, Fa, g_act, t.K)
        with torch.no_grad():
            Pt_num += W_fam[0] * torch.einsum("g,gnk->nk", w_act, torch.softmax(msob_f(t.xt, Ft), -1))
        w_used += float(W_fam[0])

    if float(W_fam[1]) >= 1e-4:
        _, w_act, g_act = _active_subset(w_lr, lr_grid)
        mlr_f = sslr.fit(xa, ya, None, g_act, False, t.K)
        with torch.no_grad():
            Pt_num += W_fam[1] * torch.einsum("g,gnk->nk", w_act, torch.softmax(mlr_f(t.xt, None), -1))
        w_used += float(W_fam[1])

    for j, (nm, kind, eps, gam) in enumerate(whi_specs):
        wf = W_fam[2 + j]
        if float(wf) < 1e-4:
            continue
        _, w_act, g_act = _active_subset(w_whi[nm], whi_grid)
        wa, wt_e = _whiten_fold(kind, xa, ya, Ya, t.xt, t.K, eps, gam)
        Fwa = sslr.readings(wa, wa, Ya, LADDER, a, False, self_loo=True)
        Fwt = sslr.readings(wt_e, wa, Ya, LADDER, a, False)
        mw_f = _fit_sobolev(wa, ya, Fwa, g_act, t.K)
        with torch.no_grad():
            Pt_num += wf * torch.einsum("g,gnk->nk", w_act, torch.softmax(mw_f(wt_e, Fwt), -1))
        w_used += float(wf)

    with torch.no_grad():
        Pt = Pt_num / max(w_used, 1e-12)
        it = torch.arange(len(t.yt), device=dev)
        p_mix_oof = (W_fam[:, None] * P_fams).sum(0).clamp_min(1e-12)
        oof_bits = float(-torch.log2(p_mix_oof).mean())
        tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        wt_str = ",".join(f"{nm}:{float(w):.2f}" for nm, w in zip(fam_names, W_fam))
    return [(oof_bits, tb, acc, f"CV5-Stacking-Champ [{wt_str}]")]
