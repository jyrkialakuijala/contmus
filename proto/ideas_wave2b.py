"""Wave 2B prototypes uniting Waves 1A, 1B, and 2A (ideas 7210, 6153, 616):

  7210  Track D Fairness Control: exact stratified 5-fold CV full-data plain LR-BMA
        (21 C settings, zero scale space) — isolates the exact pure scale-space gain of
        6050 and 615 at 100% full data (stored + val).
  6153  Track A Single-Encoder Champion v2: exact stratified 5-fold CV full-data BMA
        with dilution-tree prior combining 615's 4 core families + Wave 1B #1 winner
        612 (tempered q-log q=0.85 on Dense Sobolev) + Wave 1B WikiChem specialist 614
        (2-step Forman–Ricci inductive diffusion on Dense). Strictly single frozen encoder.
  616   Track C 80/20 Production Stack (Roadmap Wave 2.1): 615 + 612 (q=0.85) + zero-GPU
        CPU character 3–5-gram TF-IDF bank (95, fitted strictly inside each CV fold) inside
        exact CV5 full-data BMA with dilution-tree prior (1 frozen encoder, no MaxSim, no 234).

All three ideas are strictly inductive (zero test access during fitting, CV, whitening,
diffusion, or TF-IDF fitting) and guard K < 2 and edge cases.
"""
import math

import numpy as np
import torch

import sslr
from ideas import LADDER, dist, idea, readings_d
from ideas_next import _diff2, _helmert_Q
from ideas_wave1b import _q_log
from ideas_wave2 import _active_subset, _family_bma_from_ll, _stratified_folds, _whiten_fold
from ideas_x import cos_d_from_sim, rel_ladder, texts


class BlockSobolevSSLR(torch.nn.Module):
    """Strictly convex shared-c SSLR on the exact hyperplane Σ c_j = 1 with block-wise
    second-difference smoothness D₂ applied strictly within each scale-space block
    (avoiding artificial smoothing across bank seams or scalar diffusion columns)."""

    def __init__(self, G, dim, K, L, smooth_blocks):
        super().__init__()
        dt, dev = torch.get_default_dtype(), torch.get_default_device()
        self.L = L
        self.W = torch.nn.Parameter(torch.zeros(G, dim, K, dtype=dt, device=dev))
        self.b = torch.nn.Parameter(torch.zeros(G, K, dtype=dt, device=dev))
        self.theta = torch.nn.Parameter(torch.zeros(G, L - 1, dtype=dt, device=dev))
        self.register_buffer("Q", _helmert_Q(L, dt, dev))
        rows = []
        for s, e in smooth_blocks:
            bl = e - s
            if bl >= 3:
                D_sub = _diff2(bl, dt, dev)
                D_pad = torch.zeros(bl - 2, L, dtype=dt, device=dev)
                D_pad[:, s:e] = D_sub
                rows.append(D_pad)
        D2 = torch.cat(rows, 0) if rows else torch.zeros(0, L, dtype=dt, device=dev)
        self.register_buffer("D2", D2)

    def c_vec(self):
        return (1.0 / self.L) + self.theta @ self.Q.T

    def forward(self, x, F):
        c = self.c_vec()
        return (torch.einsum("nd,gdk->gnk", x, self.W) + self.b[:, None, :]
                + torch.einsum("nkl,gl->gnk", F, c))

    def penalty(self):
        return (self.W ** 2).sum((1, 2))

    def sobolev_penalty(self, gamma2):
        p = (self.theta ** 2).sum(1)
        if self.D2.shape[0] > 0:
            dc = self.c_vec() @ self.D2.T
            p = p + gamma2 * (dc ** 2).sum(1)
        return p


def _fit_block_sobolev(x, y, F, grid, K, smooth_blocks):
    """Fit strictly convex BlockSobolevSSLR grouped by C."""
    G, n, L = len(grid), len(x), F.shape[2]
    m = BlockSobolevSSLR(G, x.shape[1], K, L, smooth_blocks)
    groups = {}
    for g, entry in enumerate(grid):
        groups.setdefault(entry[0], []).append(g)
    for idxs in groups.values():
        sub_grid = [grid[g] for g in idxs]
        sub = BlockSobolevSSLR(len(idxs), x.shape[1], K, L, smooth_blocks)
        lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in sub_grid], dtype=x.dtype, device=x.device)
        lam_c = torch.tensor([1.0 / (2.0 * Cu * n) for _, Cu, _ in sub_grid], dtype=x.dtype, device=x.device)
        gam2 = torch.tensor([g2 for _, _, g2 in sub_grid], dtype=x.dtype, device=x.device)
        opt = torch.optim.LBFGS(sub.parameters(), lr=1.0, max_iter=800, tolerance_grad=1e-9,
                                tolerance_change=1e-13, history_size=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (sslr.bits(sub(x, F), y, False).mean(1) * sslr.LN2
                    + lam * sub.penalty() + lam_c * sub.sobolev_penalty(gam2)).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            for j, g in enumerate(idxs):
                m.W[g].copy_(sub.W[j])
                m.b[g].copy_(sub.b[j])
                m.theta[g].copy_(sub.theta[j])
    return m


def _ricci_diffusion_pair(x_tr, Y_tr, x_ev, K, a=0.003):
    """Strictly fold-local 2-step Forman–Ricci flow inductive diffusion columns (α ∈ {0.5, 0.9}).
    Returns (C_tr, C_ev) of shape (n_tr, K, 2) and (n_ev, K, 2)."""
    ns = len(x_tr)
    dev, dt = x_tr.device, x_tr.dtype
    Ds0 = dist(x_tr, x_tr)
    Ds_loo = Ds0.clone()
    Ds_loo.fill_diagonal_(float("inf"))
    d1 = max(float(Ds_loo.min(1).values.median()), 1e-4)
    tau = 0.17 * d1
    k = min(10, max(ns - 1, 1))

    D_cur = Ds_loo.clone()
    eta = 0.35
    for _ in range(2):
        _, top_i = torch.topk(D_cur, k, dim=1, largest=False)
        A = torch.zeros(ns, ns, dtype=dt, device=dev)
        A.scatter_(1, top_i, 1.0)
        A = ((A + A.T) > 0).to(dt)
        A.fill_diagonal_(0.0)
        deg = A.sum(1)
        tri = A @ A
        kappa = (4.0 - deg[:, None] - deg[None, :] + 3.0 * tri) * A
        kn = kappa / kappa.abs().max().clamp_min(1e-9)
        scale = torch.where(A > 0, torch.exp(-eta * kn), torch.ones_like(D_cur))
        D_cur = D_cur * scale

    top_d, top_i = torch.topk(D_cur, k, dim=1, largest=False)
    W = torch.zeros(ns, ns, dtype=dt, device=dev)
    W.scatter_(1, top_i, torch.exp(-top_d / tau))
    W = 0.5 * (W + W.T)
    deg_w = W.sum(1).clamp_min(1e-12)
    S = W / torch.sqrt(deg_w[:, None] * deg_w[None, :])
    eye = torch.eye(ns, dtype=dt, device=dev)

    Dq = dist(x_ev, x_tr)
    td, ti = torch.topk(Dq, k, dim=1, largest=False)
    Me = torch.zeros(len(x_ev), ns, dtype=dt, device=dev)
    w_e = torch.exp(-(td - td[:, :1]) / tau)
    Me.scatter_(1, ti, w_e / w_e.sum(1, keepdim=True).clamp_min(1e-12))

    prior = (Y_tr.sum(0) + 0.5) / (ns + 0.5 * K)
    idx = np.random.default_rng(5).permutation(ns)
    n_in = min(5, ns)
    in_folds = [torch.as_tensor(np.sort(idx[f::n_in]), dtype=torch.long, device=dev) for f in range(n_in)]

    c_tr, c_ev = [], []
    for al in (0.5, 0.9):
        A_sys = eye - al * S
        F_full = torch.linalg.solve(A_sys, (1.0 - al) * Y_tr)
        oof = torch.zeros_like(Y_tr)
        for held in in_folds:
            Y0 = Y_tr.clone()
            Y0[held] = 0.0
            oof[held] = torch.linalg.solve(A_sys, (1.0 - al) * Y0)[held]
        for P, out in ((oof, c_tr), (Me @ F_full, c_ev)):
            P = P.clamp_min(0.0)
            out.append(torch.log(((P + a * prior) / (P.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
    return torch.stack(c_tr, 2), torch.stack(c_ev, 2)


def _char_bank_pair(t_tr, t_ev, Y_tr, a=0.003):
    """Strictly fold-local character 3–5-gram TF-IDF 16-level reading bank (95)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        vec = TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(3, 5),
                              min_df=2, max_features=200_000).fit(t_tr)
    except ValueError:
        vec = TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(3, 5),
                              min_df=1, max_features=200_000).fit(t_tr)
    M_tr, M_ev = vec.transform(t_tr), vec.transform(t_ev)
    dev = Y_tr.device
    D_tr = cos_d_from_sim(torch.as_tensor((M_tr @ M_tr.T).toarray(), device=dev))
    D_ev = cos_d_from_sim(torch.as_tensor((M_ev @ M_tr.T).toarray(), device=dev))
    taus = rel_ladder(D_tr)
    return readings_d(D_tr, Y_tr, taus, a, loo=True), readings_d(D_ev, Y_tr, taus, a)


# ---------------------------------------------------------------- 7210: Track D CV5 Full-Data Plain LR-BMA

@idea(7210)
def cv5_full_data_lr_bma(t):
    """Track D Fairness Control: exact stratified 5-fold CV full-data plain LR-BMA
    (21 C settings, zero scale space) — apples-to-apples baseline for 6050 and 615 at 100% N."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "CV5-LR-BMA (single class)")]
    xa = torch.cat([t.xs, t.xv])
    ya = torch.cat([t.ys, t.yv])
    N = len(xa)
    dev, dt = xa.device, xa.dtype
    folds = _stratified_folds(ya.detach().cpu().numpy(), n_folds=5, seed=13)
    all_idx = np.arange(N)
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    ll_lr = torch.zeros(len(lr_grid), dtype=dt, device=dev)

    for held_np in folds:
        keep_np = np.setdiff1d(all_idx, held_np, assume_unique=True)
        if len(keep_np) < 2 or len(held_np) == 0:
            continue
        keep = torch.as_tensor(keep_np, dtype=torch.long, device=dev)
        held = torch.as_tensor(held_np, dtype=torch.long, device=dev)
        ih = torch.arange(len(held), device=dev)
        mlr = sslr.fit(xa[keep], ya[keep], None, lr_grid, False, t.K)
        with torch.no_grad():
            ll_lr += torch.log_softmax(mlr(xa[held], None), -1)[:, ih, ya[held]].sum(1)

    lz_lr, w_lr = _family_bma_from_ll(ll_lr)
    _, w_act, g_act = _active_subset(w_lr, lr_grid)
    mlr_f = sslr.fit(xa, ya, None, g_act, False, t.K)
    with torch.no_grad():
        Pt = torch.einsum("g,gnk->nk", w_act, torch.softmax(mlr_f(t.xt, None), -1))
        it = torch.arange(len(t.yt), device=dev)
        cv_bits = float(-lz_lr / (N * sslr.LN2))
        tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        neff = 1.0 / float((w_lr ** 2).sum())
    return [(cv_bits, tb, acc, f"CV5-LR-BMA neff={neff:.2g}")]


# ---------------------------------------------------------------- 6153: Track A Champion v2

@idea(6153)
def cv5_track_a_v2(t):
    """Track A Single-Encoder Champion v2: exact stratified 5-fold CV full-data BMA with
    dilution-tree prior over 6 strictly inductive single-encoder families:
      Dense(q=1) [1/6], Dense(q=0.85) [1/6], Dense+Ricci(614) [1/6],
      LR [1/4], Active-Σ_W [1/8], Active-Total-Σ [1/8]."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "CV5-TrackA-v2 (single class)")]
    a = 0.003
    xa = torch.cat([t.xs, t.xv])
    ya = torch.cat([t.ys, t.yv])
    N = len(xa)
    dev, dt = xa.device, xa.dtype
    folds = _stratified_folds(ya.detach().cpu().numpy(), n_folds=5, seed=13)
    all_idx = np.arange(N)

    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    sob_grid = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]
    g24 = [(C, Cu, 4.0) for C in sslr.CS_READ_LOW for Cu in sslr.CU]

    ll_d = torch.zeros(len(sob_grid), dtype=dt, device=dev)
    ll_q = torch.zeros(len(g24), dtype=dt, device=dev)
    ll_r = torch.zeros(len(g24), dtype=dt, device=dev)
    ll_lr = torch.zeros(len(lr_grid), dtype=dt, device=dev)
    ll_lda = torch.zeros(len(g24), dtype=dt, device=dev)
    ll_tot = torch.zeros(len(g24), dtype=dt, device=dev)

    for held_np in folds:
        keep_np = np.setdiff1d(all_idx, held_np, assume_unique=True)
        if len(keep_np) < 2 or len(held_np) == 0:
            continue
        keep = torch.as_tensor(keep_np, dtype=torch.long, device=dev)
        held = torch.as_tensor(held_np, dtype=torch.long, device=dev)
        xk, yk, xh, yh = xa[keep], ya[keep], xa[held], ya[held]
        Yk = torch.nn.functional.one_hot(yk, t.K).to(dt)
        ih = torch.arange(len(yh), device=dev)

        mlr = sslr.fit(xk, yk, None, lr_grid, False, t.K)
        with torch.no_grad():
            ll_lr += torch.log_softmax(mlr(xh, None), -1)[:, ih, yh].sum(1)

        Fk = sslr.readings(xk, xk, Yk, LADDER, a, False, self_loo=True)
        Fh = sslr.readings(xh, xk, Yk, LADDER, a, False)
        md = _fit_block_sobolev(xk, yk, Fk, sob_grid, t.K, [(0, 16)])
        with torch.no_grad():
            ll_d += torch.log_softmax(md(xh, Fh), -1)[:, ih, yh].sum(1)

        Fk_q, Fh_q = _q_log(Fk, 0.85), _q_log(Fh, 0.85)
        mq = _fit_block_sobolev(xk, yk, Fk_q, g24, t.K, [(0, 16)])
        with torch.no_grad():
            ll_q += torch.log_softmax(mq(xh, Fh_q), -1)[:, ih, yh].sum(1)

        Rk, Rh = _ricci_diffusion_pair(xk, Yk, xh, t.K, a=a)
        mr = _fit_block_sobolev(xk, yk, torch.cat([Fk, Rk], 2), g24, t.K, [(0, 16)])
        with torch.no_grad():
            ll_r += torch.log_softmax(mr(xh, torch.cat([Fh, Rh], 2)), -1)[:, ih, yh].sum(1)

        for kind, eps, gam, ll_acc in (("lda", 0.1, 0.5, ll_lda), ("tot", 0.1, 0.25, ll_tot)):
            wk, wh = _whiten_fold(kind, xk, yk, Yk, xh, t.K, eps, gam)
            Fwk = sslr.readings(wk, wk, Yk, LADDER, a, False, self_loo=True)
            Fwh = sslr.readings(wh, wk, Yk, LADDER, a, False)
            mw = _fit_block_sobolev(wk, yk, Fwk, g24, t.K, [(0, 16)])
            with torch.no_grad():
                ll_acc += torch.log_softmax(mw(wh, Fwh), -1)[:, ih, yh].sum(1)

    names = ["dense", "q85", "ricci", "LR", "lda", "tot"]
    priors = [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0]
    lls = [ll_d, ll_q, ll_r, ll_lr, ll_lda, ll_tot]
    bmas = [_family_bma_from_ll(ll) for ll in lls]
    log_post = torch.tensor([lz + math.log(p) for (lz, _), p in zip(bmas, priors)], dtype=dt, device=dev)
    W_fam = torch.softmax(log_post, 0)

    Ya = torch.nn.functional.one_hot(ya, t.K).to(dt)
    Pt_num = torch.zeros(len(t.yt), t.K, dtype=dt, device=dev)
    w_used = 0.0
    Fa = Ft = None
    if any(float(W_fam[i]) >= 1e-4 for i in (0, 1, 2)):
        Fa = sslr.readings(xa, xa, Ya, LADDER, a, False, self_loo=True)
        Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)

    if float(W_fam[0]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[0][1], sob_grid)
        m = _fit_block_sobolev(xa, ya, Fa, ga, t.K, [(0, 16)])
        with torch.no_grad():
            Pt_num += W_fam[0] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, Ft), -1))
        w_used += float(W_fam[0])

    if float(W_fam[1]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[1][1], g24)
        m = _fit_block_sobolev(xa, ya, _q_log(Fa, 0.85), ga, t.K, [(0, 16)])
        with torch.no_grad():
            Pt_num += W_fam[1] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, _q_log(Ft, 0.85)), -1))
        w_used += float(W_fam[1])

    if float(W_fam[2]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[2][1], g24)
        Ra, Rt = _ricci_diffusion_pair(xa, Ya, t.xt, t.K, a=a)
        m = _fit_block_sobolev(xa, ya, torch.cat([Fa, Ra], 2), ga, t.K, [(0, 16)])
        with torch.no_grad():
            Pt_num += W_fam[2] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, torch.cat([Ft, Rt], 2)), -1))
        w_used += float(W_fam[2])

    if float(W_fam[3]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[3][1], lr_grid)
        m = sslr.fit(xa, ya, None, ga, False, t.K)
        with torch.no_grad():
            Pt_num += W_fam[3] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, None), -1))
        w_used += float(W_fam[3])

    for idx_f, (kind, eps, gam) in ((4, ("lda", 0.1, 0.5)), (5, ("tot", 0.1, 0.25))):
        if float(W_fam[idx_f]) < 1e-4:
            continue
        _, wa, ga = _active_subset(bmas[idx_f][1], g24)
        wa_e, wt_e = _whiten_fold(kind, xa, ya, Ya, t.xt, t.K, eps, gam)
        Fwa = sslr.readings(wa_e, wa_e, Ya, LADDER, a, False, self_loo=True)
        Fwt = sslr.readings(wt_e, wa_e, Ya, LADDER, a, False)
        m = _fit_block_sobolev(wa_e, ya, Fwa, ga, t.K, [(0, 16)])
        with torch.no_grad():
            Pt_num += W_fam[idx_f] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(wt_e, Fwt), -1))
        w_used += float(W_fam[idx_f])

    with torch.no_grad():
        Pt = Pt_num / max(w_used, 1e-12)
        it = torch.arange(len(t.yt), device=dev)
        cv_bits = float(-torch.logsumexp(log_post, 0) / (N * sslr.LN2))
        tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        top = sorted(zip(W_fam.tolist(), names), reverse=True)[:4]
        wt_str = ",".join(f"{nm}:{w:.2f}" for w, nm in top if w >= 0.005)
    return [(cv_bits, tb, acc, f"CV5-TrackA-v2 [{wt_str}]")]


# ---------------------------------------------------------------- 616: Track C 80/20 Production Stack

@idea(616)
def cv5_8020_production_stack(t):
    """Track C 80/20 Production Stack (Roadmap Wave 2.1): 1 frozen encoder + zero-GPU CPU
    character 3–5-gram TF-IDF bank (95) inside exact CV5 full-data BMA with dilution-tree prior:
      Dense(q=1) [1/8], Dense(q=0.85) [1/8], LR [1/4], Active-Σ_W [1/8], Active-Total-Σ [1/8],
      Dense+Char(95) [1/4]. No second neural encoder, no MaxSim, no transductive 234."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "CV5-8020-Prod (single class)")]
    a = 0.003
    xa = torch.cat([t.xs, t.xv])
    ya = torch.cat([t.ys, t.yv])
    ts, tv, tt = texts(t)
    ta = list(ts) + list(tv)
    tt_list = list(tt)
    N = len(xa)
    dev, dt = xa.device, xa.dtype
    folds = _stratified_folds(ya.detach().cpu().numpy(), n_folds=5, seed=13)
    all_idx = np.arange(N)

    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    sob_grid = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]
    g24 = [(C, Cu, 4.0) for C in sslr.CS_READ_LOW for Cu in sslr.CU]

    ll_d = torch.zeros(len(sob_grid), dtype=dt, device=dev)
    ll_q = torch.zeros(len(g24), dtype=dt, device=dev)
    ll_lr = torch.zeros(len(lr_grid), dtype=dt, device=dev)
    ll_lda = torch.zeros(len(g24), dtype=dt, device=dev)
    ll_tot = torch.zeros(len(g24), dtype=dt, device=dev)
    ll_ch = torch.zeros(len(g24), dtype=dt, device=dev)

    for held_np in folds:
        keep_np = np.setdiff1d(all_idx, held_np, assume_unique=True)
        if len(keep_np) < 2 or len(held_np) == 0:
            continue
        keep = torch.as_tensor(keep_np, dtype=torch.long, device=dev)
        held = torch.as_tensor(held_np, dtype=torch.long, device=dev)
        xk, yk, xh, yh = xa[keep], ya[keep], xa[held], ya[held]
        Yk = torch.nn.functional.one_hot(yk, t.K).to(dt)
        ih = torch.arange(len(yh), device=dev)

        mlr = sslr.fit(xk, yk, None, lr_grid, False, t.K)
        with torch.no_grad():
            ll_lr += torch.log_softmax(mlr(xh, None), -1)[:, ih, yh].sum(1)

        Fk = sslr.readings(xk, xk, Yk, LADDER, a, False, self_loo=True)
        Fh = sslr.readings(xh, xk, Yk, LADDER, a, False)
        md = _fit_block_sobolev(xk, yk, Fk, sob_grid, t.K, [(0, 16)])
        with torch.no_grad():
            ll_d += torch.log_softmax(md(xh, Fh), -1)[:, ih, yh].sum(1)

        Fk_q, Fh_q = _q_log(Fk, 0.85), _q_log(Fh, 0.85)
        mq = _fit_block_sobolev(xk, yk, Fk_q, g24, t.K, [(0, 16)])
        with torch.no_grad():
            ll_q += torch.log_softmax(mq(xh, Fh_q), -1)[:, ih, yh].sum(1)

        tk_txt = [ta[i] for i in keep_np]
        th_txt = [ta[i] for i in held_np]
        Ck, Ch = _char_bank_pair(tk_txt, th_txt, Yk, a=a)
        mch = _fit_block_sobolev(xk, yk, torch.cat([Fk, Ck], 2), g24, t.K, [(0, 16), (16, 32)])
        with torch.no_grad():
            ll_ch += torch.log_softmax(mch(xh, torch.cat([Fh, Ch], 2)), -1)[:, ih, yh].sum(1)

        for kind, eps, gam, ll_acc in (("lda", 0.1, 0.5, ll_lda), ("tot", 0.1, 0.25, ll_tot)):
            wk, wh = _whiten_fold(kind, xk, yk, Yk, xh, t.K, eps, gam)
            Fwk = sslr.readings(wk, wk, Yk, LADDER, a, False, self_loo=True)
            Fwh = sslr.readings(wh, wk, Yk, LADDER, a, False)
            mw = _fit_block_sobolev(wk, yk, Fwk, g24, t.K, [(0, 16)])
            with torch.no_grad():
                ll_acc += torch.log_softmax(mw(wh, Fwh), -1)[:, ih, yh].sum(1)

    names = ["dense", "q85", "LR", "lda", "tot", "char95"]
    priors = [1.0 / 8.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 4.0]
    lls = [ll_d, ll_q, ll_lr, ll_lda, ll_tot, ll_ch]
    bmas = [_family_bma_from_ll(ll) for ll in lls]
    log_post = torch.tensor([lz + math.log(p) for (lz, _), p in zip(bmas, priors)], dtype=dt, device=dev)
    W_fam = torch.softmax(log_post, 0)

    Ya = torch.nn.functional.one_hot(ya, t.K).to(dt)
    Pt_num = torch.zeros(len(t.yt), t.K, dtype=dt, device=dev)
    w_used = 0.0
    Fa = Ft = None
    if any(float(W_fam[i]) >= 1e-4 for i in (0, 1, 5)):
        Fa = sslr.readings(xa, xa, Ya, LADDER, a, False, self_loo=True)
        Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)

    if float(W_fam[0]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[0][1], sob_grid)
        m = _fit_block_sobolev(xa, ya, Fa, ga, t.K, [(0, 16)])
        with torch.no_grad():
            Pt_num += W_fam[0] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, Ft), -1))
        w_used += float(W_fam[0])

    if float(W_fam[1]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[1][1], g24)
        m = _fit_block_sobolev(xa, ya, _q_log(Fa, 0.85), ga, t.K, [(0, 16)])
        with torch.no_grad():
            Pt_num += W_fam[1] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, _q_log(Ft, 0.85)), -1))
        w_used += float(W_fam[1])

    if float(W_fam[2]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[2][1], lr_grid)
        m = sslr.fit(xa, ya, None, ga, False, t.K)
        with torch.no_grad():
            Pt_num += W_fam[2] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, None), -1))
        w_used += float(W_fam[2])

    for idx_f, (kind, eps, gam) in ((3, ("lda", 0.1, 0.5)), (4, ("tot", 0.1, 0.25))):
        if float(W_fam[idx_f]) < 1e-4:
            continue
        _, wa, ga = _active_subset(bmas[idx_f][1], g24)
        wa_e, wt_e = _whiten_fold(kind, xa, ya, Ya, t.xt, t.K, eps, gam)
        Fwa = sslr.readings(wa_e, wa_e, Ya, LADDER, a, False, self_loo=True)
        Fwt = sslr.readings(wt_e, wa_e, Ya, LADDER, a, False)
        m = _fit_block_sobolev(wa_e, ya, Fwa, ga, t.K, [(0, 16)])
        with torch.no_grad():
            Pt_num += W_fam[idx_f] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(wt_e, Fwt), -1))
        w_used += float(W_fam[idx_f])

    if float(W_fam[5]) >= 1e-4:
        _, wa, ga = _active_subset(bmas[5][1], g24)
        Ca, Ct = _char_bank_pair(ta, tt_list, Ya, a=a)
        m = _fit_block_sobolev(xa, ya, torch.cat([Fa, Ca], 2), ga, t.K, [(0, 16), (16, 32)])
        with torch.no_grad():
            Pt_num += W_fam[5] * torch.einsum("g,gnk->nk", wa, torch.softmax(m(t.xt, torch.cat([Ft, Ct], 2)), -1))
        w_used += float(W_fam[5])

    with torch.no_grad():
        Pt = Pt_num / max(w_used, 1e-12)
        it = torch.arange(len(t.yt), device=dev)
        cv_bits = float(-torch.logsumexp(log_post, 0) / (N * sslr.LN2))
        tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
        acc = float((Pt.argmax(1) == t.yt).double().mean())
        top = sorted(zip(W_fam.tolist(), names), reverse=True)[:4]
        wt_str = ",".join(f"{nm}:{w:.2f}" for w, nm in top if w >= 0.005)
    return [(cv_bits, tb, acc, f"CV5-8020-Prod [{wt_str}]")]
