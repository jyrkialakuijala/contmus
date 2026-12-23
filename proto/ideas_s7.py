"""Batch 7 of the improvement ideas: the remaining experiment ideas of sections 1-14
(selection details, priors, label structure, tau variants, memory sampling, cascades,
binary specialisation)."""
import numpy as np
import torch

import sslr
from ideas import (BACKOFF, GRID16, LADDER, dist, fit_score, fit_score_x, gated, idea, knn_dist,
                   lr_probs, readings_d, ref_cands, reference, cached_choice, with_penalty)
from ideas_s4 import ParamC, d1_median, fit_model, grid_model, peak_index, score_model, sum_only
from ideas_s5 import NL, cache, chosen_model, kernel_readings, plain, prior_of
from ideas_s6 import W, custom_backoff, enc_task, other_choices

# ---------------------------------------------------------------- selection details


@idea(153)
def grid_pruning(t):
    """Only the grid points chosen by at least one other task (same encoder) are candidates."""
    ch = set(other_choices(t))
    c = ref_cands(t)
    return [c[i] for i in sorted(ch)] or c


@idea(155)
def bits_and_accuracy(t):
    """Selection that refuses a candidate which wins on validation bits but loses validation
    accuracy against the validation-best LR: then the best candidate that does not lose
    accuracy, else LR (cache based, accuracy recomputed)."""
    cand, where = reference(t)
    ps, pv, pt = lr_probs(t)
    acc_lr = float((pv.argmax(1) == t.yv).double().mean())
    out = []
    for (vb, tb, acc, tag), (a, gi, m) in zip(cand, where):
        with torch.no_grad():
            z = m(t.xv, t.F(a)[1])[gi]
        if float((z.argmax(1) == t.yv).double().mean()) >= acc_lr:
            out.append((vb, tb, acc, tag))
    if not out:
        c = cache(t)
        lv, lt = NL(c["lr_v"]).mean(1), NL(c["lr_t"]).mean(1)
        g = int(np.argmin(lv))
        return [(float(lv[g]), float(lt[g]), None, "LR (accuracy rule)")]
    return out


@idea(173)
def robust_selection(t):
    """Selection by validation bits with each example's loss capped at 6 bits (robust to a
    few confident mistakes); the reported metric stays plain bits (cache based)."""
    c = cache(t)
    ev = np.minimum(NL(c["ref_v"]), 6.0).mean(1)
    g = int(np.argmin(ev))
    return [(float(ev[g]), float(NL(c["ref_t"][g]).mean()), None, f"{c['ref_tag'][g]} capped")]


@idea(146)
def mdl_choice(t):
    """Selection by validation code length plus the bits to name the choice: log₂ 96 for a
    reading model, log₂ 21 for LR, plus 1 bit for which family (cache based): mostly matters
    for tiny validation sets."""
    c = cache(t)
    n = c["ref_v"].shape[1]
    rv, lv = NL(c["ref_v"]).sum(1), NL(c["lr_v"]).sum(1)
    gr, gl = int(np.argmin(rv)), int(np.argmin(lv))
    r_cost, l_cost = rv[gr] + np.log2(96) + 1, lv[gl] + np.log2(21) + 1
    if r_cost <= l_cost:
        return [(float(r_cost / n), float(NL(c["ref_t"][gr]).mean()), None, f"{c['ref_tag'][gr]} MDL")]
    return [(float(l_cost / n), float(NL(c["lr_t"][gl]).mean()), None, f"LR C={c['lr_C'][gl]:g} MDL")]


@idea(145)
def laplace_evidence(t):
    """Among the 8 validation-best settings, choose by validation bits plus a Laplace-style
    complexity charge ½·Σ log(1 + n·c_j²/(2C_c n)⁻¹) over the level weights (larger, sharper
    c costs more); a crude Bayesian-evidence correction."""
    cand, where = reference(t)
    order = np.argsort([c[0] for c in cand])[:8]
    n = len(t.xs)
    out = []
    for i in order:
        a, gi, m = where[i]
        C, Cu, T = GRID16[gi]
        c = m.c[gi].detach()
        charge = 0.5 * float(torch.log1p(c ** 2 * 2 * Cu * n).sum()) / len(t.xv)
        out.append((cand[i][0] + charge / np.log(2), cand[i][1], cand[i][2], cand[i][3] + " evidence"))
    return out


@idea(147)
def penalty_with_n(t):
    """C_c scaled with task size: C_c × min(1, n/1000)² (stronger level regularization on the
    small tasks), the rest as the reference."""
    s = min(1.0, len(t.xs) / 1000.0) ** 2
    grid = [(C, Cu * s, T) for C, Cu, T in GRID16]
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a), grid, f" a={a:g} Cc×{s:.2f}", coef="shared")
        cand += c
    return cand


@idea(148)
def level_dropout(t):
    """Level dropout as its expected penalty: each column dropped with p = 0.2 adds
    p/(1−p)·Σ_j c_j² · mean_nk (F_nkj − mean_k F_nkj)² (the quadratic dropout regularizer)."""
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        v = ((Fs - Fs.mean(1, keepdim=True)) ** 2).mean((0, 1))
        old = sslr.SSLR.level_penalty

        def pen(self, target, v=v):
            return old(self, target) + 0.25 * (self.c ** 2 * v).sum(-1) * len(t.xs)
        sslr.SSLR.level_penalty = pen
        try:
            c, _ = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g} level dropout", coef="shared")
        finally:
            sslr.SSLR.level_penalty = old
        cand += c
    return cand


@idea(151)
def two_stage(t):
    """W and b fitted on the stored part (as LR plus the reference's readings), then c and b
    refitted on the validation quarter only with W frozen; selection by stored-part LOO bits
    is impossible, so candidates are scored on validation (optimistic) and the most
    regularized C_c is used: honest only as a check of what c learned on validation does."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    Fs, Fv, Ft = t.F(a)
    Wf, bf = m.W[gi].detach(), m.b[gi].detach()
    c = torch.nn.Parameter(m.c[gi].detach().clone())
    b = torch.nn.Parameter(bf.clone())
    opt = torch.optim.LBFGS([c, b], lr=1.0, max_iter=500, line_search_fn="strong_wolfe")
    C, Cu, T = GRID16[gi]
    lam = 1.0 / (2 * Cu * len(t.xv))

    def z(x, F):
        return b + x @ Wf + torch.einsum("nkl,l->nk", F, c)

    def closure():
        opt.zero_grad()
        cc = c[None, None, :]
        pen = sslr.SUM_RATIO * (c.sum() - 1) ** 2 + (torch.sqrt(c * c + 1e-6).sum() - T) ** 2
        loss = torch.nn.functional.cross_entropy(z(t.xv, Fv), t.yv) + lam * (pen + ((b - bf) ** 2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        zt = z(t.xt, Ft)
    tb = float(sslr.bits(zt[None], t.yt, False).mean())
    return [(0.0, tb, float((zt.argmax(1) == t.yt).double().mean()), cand[g][3] + " c refit on val")]


# ---------------------------------------------------------------- priors and label structure

@idea(116)
def smoothed_prior(t):
    """π estimated with 5 pseudo-counts per class (instead of 0.5) in the backoff."""
    prior = (t.Ys.sum(0) + 5) / (len(t.Ys) + 5 * t.K)
    return custom_backoff(t, lambda w, m, a: (m + a * prior) / (m.sum(1, keepdim=True) + a), " π +5")


@idea(119)
def no_hot_backoff(t):
    """No backoff at the hot levels (τ above 0.17·d₁); backoff a only at the colder ones."""
    tp = LADDER[peak_index(t)]
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    prior = prior_of(t)

    def F(a):
        def R(D, loo):
            out = []
            pr = sslr.loo_prior(t.Ys) if loo else prior
            for tau in LADDER:
                aj = a if tau <= tp else 1e-12
                w = torch.exp(-D / tau)
                if loo:
                    w = w - torch.diag(torch.diag(w))
                out.append(torch.log(((w @ t.Ys + aj * pr) / (w.sum(1, keepdim=True) + aj)).clamp_min(1e-12)))
            return torch.stack(out, 2)
        return R(D3[0], True), R(D3[1], False), R(D3[2], False)
    return grid_model(t, plain(t), F=F, tag=" no hot backoff")


@idea(137)
def per_level_bias(t):
    """A class bias per level: z += Σ_j c_j β_jk (the readings shifted per level and class),
    β L2-pulled to 0 under C_c."""
    class M(sslr.SSLR):
        def __init__(s, G):
            super().__init__(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
            s.beta = torch.nn.Parameter(torch.zeros(G, len(LADDER), t.K))

        def forward(s, x, F):
            return super().forward(x, F) + torch.einsum("gl,glk->gk", s.c, s.beta)[:, None, :]

    pen = lambda m, target: m.level_penalty(target) + (m.beta ** 2).sum((1, 2))
    return grid_model(t, lambda G, Fs: M(G), pen=pen, tag=" per-level bias")


@idea(243)
def ordinal_smoothing(t):
    """For tasks whose labels look ordinal (only applied when the class names are ordered
    integers: all tasks here use 0 … K−1, so applied to K ≥ 3): stored labels smoothed 80/20
    onto the neighbouring label values."""
    if t.K < 3:
        return ref_cands(t)
    Ysm = 0.8 * t.Ys
    Ysm[:, 1:] += 0.1 * t.Ys[:, :-1]
    Ysm[:, :-1] += 0.1 * t.Ys[:, 1:]
    Ysm = Ysm / Ysm.sum(1, keepdim=True)
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, Ys=Ysm), tag=" ordinal")


@idea(258)
def class_similarity(t):
    """Readings with labels smoothed by a learned class-similarity matrix: S = row-normalized
    co-occurrence of labels among stored nearest-neighbour pairs (out of self), stored label
    y → 0.8 y + 0.2 y S."""
    Ds = dist(t.xs, t.xs)
    Ds.fill_diagonal_(float("inf"))
    nb = Ds.argmin(1)
    S = t.Ys.T @ t.Ys[nb] + 0.1
    S = S / S.sum(1, keepdim=True)
    Ysm = 0.8 * t.Ys + 0.2 * t.Ys @ S
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, Ys=Ysm), tag=" class similarity")


@idea(257)
def binary_one_logit(t):
    """For binary tasks: one logit z = b + w·x + Σ c_j (log p_j1 − log p_j0) instead of a
    2-class softmax with its redundant parameters (identical model; checks the penalty's
    effect of the redundancy). Other tasks: the reference."""
    if t.K != 2:
        return ref_cands(t)

    class M(sslr.SSLR):
        def forward(s, x, F):
            z = s.b[:, None, 1:2] + torch.einsum("nd,gd->gn", x, s.W[:, :, 1])[:, :, None] \
                + torch.einsum("nl,gl->gn", F[:, 1, :] - F[:, 0, :], s.c)[:, :, None]
            return torch.cat([torch.zeros_like(z), z], 2)
    return grid_model(t, lambda G, Fs: M(G, t.xs.shape[1], t.K, len(LADDER), coef="shared"), tag=" one logit")


@idea(250)
def shared_readings_heads(t):
    """Multi-task heads stand-in: c shared with the family (fixed to the family's mean c from
    the stored c vectors, other tasks only), only W and b fitted per task."""
    from ideas_s4 import cvecs
    from mteb_extra_summary import family
    import json
    import pathlib
    enc, task = enc_task(t)
    fam = family(task)
    rows = []
    for e in ("bge", "minilm"):
        rows += [r["c"] for r in json.load(open(pathlib.Path(__file__).parent / "results" / "sslr" / f"cvec_{e}.json"))
                 if r["task"] != task and family(r["task"]) == fam]
    if not rows:
        return ref_cands(t)
    c = np.mean(rows, 0)
    c = c / c.sum()
    grid = [(C, None, 0.0) for C in sslr.CS_READ_LOW]
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        m = sslr.fit(t.xs, t.ys, Fs, grid, False, t.K, fixed=list(c))
        vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
        cand += [(vb, tb, acc, f"C={C_:g} a={a:g} family c") for (C_, _, _), (vb, _), (tb, acc) in zip(grid, vs, ts)]
    return cand


@idea(252)
def pairwise_coupling(t):
    """For K ≥ 3: one more bank of readings from pairwise class shares (for each class k, the
    mean over j ≠ k of m_k/(m_k + m_j) at each level), next to the 16 levels."""
    if t.K < 3:
        return ref_cands(t)
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))

    def pw(D, loo, a):
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if loo:
                w.fill_diagonal_(0.0)
            m = w @ t.Ys + a
            r = m[:, :, None] / (m[:, :, None] + m[:, None, :])
            r = (r.sum(2) - 0.5) / (t.K - 1)
            out.append(torch.log(r.clamp_min(1e-12)))
        return torch.stack(out, 2)

    def F(a):
        return tuple(torch.cat([X, pw(D, loo, a)], 2) for X, D, loo in zip(t.F(a), D3, (True, False, False)))
    return with_penalty(t, sslr.SSLR.level_penalty, " +pairwise", F=F)


@idea(248)
def hierarchical_output(t):
    """For K ≥ 8: classes grouped into √K clusters by their mean embeddings; a second bank of
    readings at the group level (each class gets its group's reading), next to the 16 levels."""
    if t.K < 8:
        return ref_cands(t)
    from sklearn.cluster import KMeans
    mu = (t.Ys.T @ t.xs) / t.Ys.sum(0)[:, None].clamp_min(1)
    ng = int(round(np.sqrt(t.K)))
    grp = KMeans(ng, n_init=4, random_state=0).fit_predict(mu.cpu().numpy())
    Gm = torch.nn.functional.one_hot(torch.tensor(grp, dtype=torch.long), ng).double()      # (K, ng)
    Yg = t.Ys @ Gm
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    pg = (Yg.sum(0) + 0.5) / (len(Yg) + 0.5 * ng)

    def gr(D, loo, a):
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if loo:
                w.fill_diagonal_(0.0)
            p = (w @ Yg + a * pg) / (w.sum(1, keepdim=True) + a)
            out.append(torch.log(p.clamp_min(1e-12)) @ Gm.T)
        return torch.stack(out, 2)

    def F(a):
        return tuple(torch.cat([X, gr(D, loo, a)], 2) for X, D, loo in zip(t.F(a), D3, (True, False, False)))
    return with_penalty(t, sslr.SSLR.level_penalty, f" +{ng} groups", F=F)


# ---------------------------------------------------------------- τ variants

@idea(13)
def per_class_tau(t):
    """Per-class temperatures: class k's kernel mass at level j uses τ_j · s_k, s_k = class k's
    median within-class nearest-neighbour distance / the overall median d₁."""
    Ds = dist(t.xs, t.xs)
    Ds.fill_diagonal_(float("inf"))
    d1 = Ds.min(1).values
    s = torch.ones(t.K)
    for k in range(t.K):
        idx = t.ys == k
        if idx.sum() > 1:
            s[k] = Ds[idx][:, idx].min(1).values.median() / d1.median().clamp_min(1e-12)
    s = s.clamp(0.25, 4.0)
    prior = prior_of(t)
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    sy = (t.Ys @ s)[None]                  # each stored point's class scale

    def F(a):
        def R(D, loo):
            out = []
            pr = sslr.loo_prior(t.Ys) if loo else prior
            for tau in LADDER:
                w = torch.exp(-D / (tau * sy))
                if loo:
                    w = w - torch.diag(torch.diag(w))
                out.append(torch.log(((w @ t.Ys + a * pr) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
            return torch.stack(out, 2)
        return R(D3[0], True), R(D3[1], False), R(D3[2], False)
    return grid_model(t, plain(t), F=F, tag=" per-class τ")


@idea(203)
def per_class_tau_large_k(t):
    """13 applied only to tasks with K ≥ 10 (Yahoo, Arxiv and similar); the reference elsewhere."""
    return per_class_tau(t) if t.K >= 10 else ref_cands(t)


@idea(16)
def intrinsic_dim_ladder(t):
    """A relative ladder (as idea 1) whose centre is 0.17·d₁ · (m̂/10)^(1/2), m̂ the TwoNN
    intrinsic-dimension estimate of the stored set: higher intrinsic dimension, hotter centre."""
    Ds = dist(t.xs, t.xs)
    Ds.fill_diagonal_(float("inf"))
    s = torch.sqrt(torch.sort(Ds, 1).values[:, :2].clamp_min(1e-12))
    mu = (s[:, 1] / s[:, 0]).clamp_min(1 + 1e-6)
    mhat = float(len(mu) / torch.log(mu).sum())
    c0 = 0.17 * d1_median(t) * (mhat / 10) ** 0.5
    taus = c0 * 2.0 ** ((np.arange(16) - 8) / 2.0)
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a, taus), GRID16, f" a={a:g} m̂={mhat:.1f}", coef="shared")
        cand += c
    return cand


@idea(18)
def asymmetric_tau(t):
    """Binary tasks: the class-1 neighbours read at τ_j and the class-0 neighbours at 2τ_j
    (and the reverse, as a second bank): asymmetric kernels, 32 columns."""
    if t.K != 2:
        return ref_cands(t)
    prior = prior_of(t)
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))

    def R(D, loo, a, f0, f1):
        out = []
        pr = sslr.loo_prior(t.Ys) if loo else prior
        sc = (t.Ys @ torch.tensor([f0, f1]))[None]
        for tau in LADDER:
            w = torch.exp(-D / (tau * sc))
            if loo:
                w = w - torch.diag(torch.diag(w))
            out.append(torch.log(((w @ t.Ys + a * pr) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)

    def F(a):
        return tuple(torch.cat([R(D, loo, a, 2.0, 1.0), R(D, loo, a, 1.0, 2.0)], 2)
                     for D, loo in zip(D3, (True, False, False)))
    return with_penalty(t, sslr.SSLR.level_penalty, " asymmetric τ", F=F)


@idea(6)
def adaptive_learned_tau_prior(t):
    """Three learned temperatures (log τ free) started at 0.17·d₁·{½, 1, 2} with a log-normal
    prior (half-octave width) towards those starts, c over the 3 readings."""
    c0 = 0.17 * d1_median(t)
    base = torch.log(torch.tensor([c0 / 2, c0, 2 * c0]))
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    for D, loo in zip(D3, (True, False, False)):
        if loo:
            D.fill_diagonal_(float("inf"))
    prior = prior_of(t)

    class M(sslr.SSLR):
        def __init__(s, G, a):
            super().__init__(G, t.xs.shape[1], t.K, 3, coef="shared")
            s.lt = torch.nn.Parameter(base.expand(G, -1).clone())
            s.a = a

        def forward(s, x, D):
            tau = torch.exp(s.lt)[:, None, None, :]                       # (G,1,1,3)
            w = torch.exp(-D[None, :, :, None] / tau)                     # (G,n,ns,3)
            m = torch.einsum("gnsl,sk->gnkl", w, t.Ys)
            R = torch.log((m + s.a * prior[None, None, :, None]) / (w.sum(2)[:, :, None, :] + s.a))
            z = s.b[:, None, :] + torch.einsum("nd,gdk->gnk", x, s.W)
            return z + torch.einsum("gnkl,gl->gnk", R, s.c)

    grid = [(C, Cu, T) for C in sslr.CS_READ_LOW for Cu in (0.1, 1) for T in (1.5,)]
    pen = lambda m, target: m.level_penalty(target) + (((m.lt - base) / (0.5 * np.log(2))) ** 2).sum(-1)
    cand = []
    for a in BACKOFF:
        m = fit_model(t, M(len(grid), a), D3[0], grid, pen=pen)
        vs, ts = sslr.score(m, t.xv, D3[1], t.yv, False), sslr.score(m, t.xt, D3[2], t.yt, False)
        cand += [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g} a={a:g} learned τ + prior")
                 for (C, Cu, T), (vb, _), (tb, acc) in zip(grid, vs, ts)]
    return cand


@idea(20)
def learned_tau_warm(t):
    """As 6 without the prior, started at the reference's spike position (the level with the
    largest c in the chosen reference model) × {½, 1, 2}."""
    cand, where, g = chosen_model(t)
    a0, gi, m0 = where[g]
    j = int(m0.c[gi].argmax())
    c0 = float(LADDER[j])
    base = torch.log(torch.tensor([c0 / 2, c0, 2 * c0]))
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    D3[0].fill_diagonal_(float("inf"))
    prior = prior_of(t)

    class M(sslr.SSLR):
        def __init__(s, G, a):
            super().__init__(G, t.xs.shape[1], t.K, 3, coef="shared")
            s.lt = torch.nn.Parameter(base.expand(G, -1).clone())
            s.a = a

        def forward(s, x, D):
            tau = torch.exp(s.lt)[:, None, None, :]
            w = torch.exp(-D[None, :, :, None] / tau)
            m = torch.einsum("gnsl,sk->gnkl", w, t.Ys)
            R = torch.log((m + s.a * prior[None, None, :, None]) / (w.sum(2)[:, :, None, :] + s.a))
            z = s.b[:, None, :] + torch.einsum("nd,gdk->gnk", x, s.W)
            return z + torch.einsum("gnkl,gl->gnk", R, s.c)

    grid = [(C, Cu, T) for C in sslr.CS_READ_LOW for Cu in (0.1, 1) for T in (1.5,)]
    out = []
    for a in BACKOFF:
        m = fit_model(t, M(len(grid), a), D3[0], grid)
        vs, ts = sslr.score(m, t.xv, D3[1], t.yv, False), sslr.score(m, t.xt, D3[2], t.yt, False)
        out += [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g} a={a:g} learned τ (warm)")
                for (C, Cu, T), (vb, _), (tb, acc) in zip(grid, vs, ts)]
    return out


@idea(19)
def tau_on_validation(t):
    """The 3-level adaptive model with its centre chosen on validation among 0.17·d₁·2^(k/2),
    k = −4 … 4 (9 centres), the rest of the grid as usual."""
    c0 = 0.17 * d1_median(t)
    out = []
    for k in range(-4, 5):
        taus = c0 * 2.0 ** (k / 2) * np.array([0.5, 1, 2])
        for a in BACKOFF:
            c, _ = fit_score(t, *t.F(a, taus), [(C, Cu, 1.5) for C in sslr.CS_READ_LOW for Cu in (0.1, 1)],
                             f" a={a:g} centre 2^{k / 2:g}", coef="shared")
            out += c
    return out


@idea(40)
def two_number_model(t):
    """Spike weight plus β log π only: one reading at 0.17·d₁ (weight free, no Σc pull) and the
    class bias; no surround."""
    c0 = 0.17 * d1_median(t)
    grid = [(C, Cu, 0.0) for C in sslr.CS_READ_LOW for Cu in sslr.CU]
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a, np.array([c0])), grid, f" a={a:g} one reading", coef="shared")
        cand += c
    return cand


@idea(49)
def jackknife_reading(t):
    """One jackknife-style bias-corrected reading at 0.17·d₁: n·log p − (n − 1)·mean_i log p₍₋ᵢ₎
    approximated by 2 log p(τ) − log p(τ·√2) (half-octave Richardson), replacing the ladder."""
    tau = 0.17 * d1_median(t)
    cand = []
    for a in BACKOFF:
        F3 = [2 * X[:, :, :1] - X[:, :, 1:] for X in t.F(a, np.array([tau, tau * np.sqrt(2)]))]
        c, _ = fit_score(t, *F3, GRID16, f" a={a:g} jackknife", coef="shared")
        cand += c
    return cand


@idea(56)
def density_ratio_reading(t):
    """Readings as class-conditional density ratios: log (m_k / n_k) − log (Σm / n), the class
    density relative to the overall density (no backoff to π; a in the counts)."""
    nk = t.Ys.sum(0)
    n = len(t.Ys)
    prior = prior_of(t)
    return custom_backoff(t, lambda w, m, a: ((m + a * prior) / (nk + a))
                          / ((m.sum(1, keepdim=True) + a) / (n + a)), " density ratio")


@idea(55)
def lateral_inhibition(t):
    """Class-contrastive readings: log p_k − ½ · mean over other classes of log p_j (lateral
    inhibition across classes), same ladder."""
    def inhibit(X):
        K = X.shape[1]
        others = (X.sum(1, keepdim=True) - X) / max(K - 1, 1)
        return X - 0.5 * others
    return grid_model(t, plain(t), F=lambda a: tuple(inhibit(X) for X in t.F(a)), tag=" lateral inhibition")


@idea(51)
def logit_adjustment(t):
    """The reference with standard logit adjustment: test logits − log π (balanced
    prediction) as a second candidate per setting; validation picks."""
    cand, where = reference(t)
    logpi = torch.log(prior_of(t))
    out = list(cand)
    for (vb, tb, acc, tag), (a, gi, m) in zip(cand, where):
        _, Fv, Ft = t.F(a)
        with torch.no_grad():
            zv, zt = m(t.xv, Fv)[gi] - logpi, m(t.xt, Ft)[gi] - logpi
        out.append((float(sslr.bits(zv[None], t.yv, False).mean()), float(sslr.bits(zt[None], t.yt, False).mean()),
                    float((zt.argmax(1) == t.yt).double().mean()), tag + " −log π"))
    return out


@idea(109)
def class_balanced_readings(t):
    """Class masses divided by class frequency before normalizing (density ratio readings
    that ignore the class prior), backoff to uniform."""
    nk = t.Ys.sum(0).clamp_min(1)
    u = torch.full((t.K,), 1.0 / t.K)
    return custom_backoff(t, lambda w, m, a: ((m / nk) / (m / nk).sum(1, keepdim=True).clamp_min(1e-300)
                                              * m.sum(1, keepdim=True) + a * u) / (m.sum(1, keepdim=True) + a),
                          " class balanced")


@idea(113)
def stretch_mixing(t):
    """Binary tasks: levels enter as stretch(p) = log p₁/p₀ assigned ±½ to the two classes
    (context-mixing style); identical to log p up to a class-constant shift, so a check."""
    if t.K != 2:
        return ref_cands(t)

    def st(X):
        s = (X[:, 1] - X[:, 0])[:, None, :]
        return torch.cat([-0.5 * s, 0.5 * s], 1)
    return grid_model(t, plain(t), F=lambda a: tuple(st(X) for X in t.F(a)), tag=" stretch")


@idea(111)
def ppm_blend(t):
    """PPM-style blending: levels combined by escape probabilities from cold to hot, p = Σ_j
    Π_{i<j} e_i (1 − e_j) p_j with e_j = a_j/(Σw_j + a_j), a_j = 1 effective neighbour, as one
    reading column next to the 16 levels."""
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    prior = prior_of(t)

    def blend(D, loo):
        rest = torch.ones(len(D), 1)
        p = torch.zeros(len(D), t.K)
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if loo:
                w.fill_diagonal_(0.0)
            S = w.sum(1, keepdim=True)
            e = 1.0 / (S + 1.0)
            p = p + rest * (1 - e) * (w @ t.Ys) / S.clamp_min(1e-300)
            rest = rest * e
        return torch.log((p + rest * prior).clamp_min(1e-12))[:, :, None]

    B = [blend(D, loo) for D, loo in zip(D3, (True, False, False))]

    def F(a):
        return tuple(torch.cat([X, b], 2) for X, b in zip(t.F(a), B))
    return with_penalty(t, sslr.SSLR.level_penalty, " +PPM blend", F=F)


# ---------------------------------------------------------------- memory sampling and data

@idea(236)
def balanced_memory(t):
    """Majority classes subsampled in the memory only (each class at most 2 × the smallest
    class's count, at least 20), LR on all."""
    g = np.random.default_rng(8)
    cnt = t.Ys.sum(0).cpu().numpy()
    cap = max(20, 2 * int(cnt[cnt > 0].min()))
    keep = np.zeros(len(t.ys))
    y = t.ys.cpu().numpy()
    for k in range(t.K):
        idx = np.where(y == k)[0]
        keep[g.permutation(idx)[:cap]] = 1
    kp = torch.tensor(keep)
    w = lambda D, tau: torch.exp(-D / tau) * kp[None]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a), tag=f" balanced memory (cap {cap})")


@idea(237)
def coreset(t):
    """A coreset memory of half the stored set chosen greedily (farthest-point / k-center),
    LR on all."""
    Ds = dist(t.xs, t.xs)
    n = len(t.xs)
    sel = [0]
    mind = Ds[0].clone()
    for _ in range(n // 2 - 1):
        i = int(mind.argmax())
        sel.append(i)
        mind = torch.minimum(mind, Ds[i])
    kp = torch.zeros(n)
    kp[torch.tensor(sel)] = 1
    w = lambda D, tau: torch.exp(-D / tau) * kp[None]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a), tag=" k-center half")


@idea(229)
def product_quantized(t):
    """Memory embeddings product-quantized (16 subspaces × 256 centroids, k-means) before the
    reading distances; queries exact (asymmetric distance)."""
    from sklearn.cluster import MiniBatchKMeans
    X = t.xs.cpu().numpy()
    dim = X.shape[1]
    sub = dim // 16
    R = np.zeros_like(X)
    for s in range(16):
        sl = slice(s * sub, (s + 1) * sub if s < 15 else dim)
        km = MiniBatchKMeans(min(256, len(X) // 2), random_state=0, n_init=3).fit(X[:, sl])
        R[:, sl] = km.cluster_centers_[km.labels_]
    xq = torch.tensor(R)
    D3 = ((2 - 2 * t.xs @ xq.T).clamp_min(0), (2 - 2 * t.xv @ xq.T).clamp_min(0), (2 - 2 * t.xt @ xq.T).clamp_min(0))
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, D3=D3), tag=" PQ memory")


@idea(228)
def int8_memory(t):
    """Memory embeddings quantized to int8 (per-dimension symmetric scale) before the
    reading distances; queries exact."""
    s = t.xs.abs().max(0).values / 127
    xq = torch.round(t.xs / s) * s
    D3 = ((2 - 2 * t.xs @ xq.T).clamp_min(0), (2 - 2 * t.xv @ xq.T).clamp_min(0), (2 - 2 * t.xt @ xq.T).clamp_min(0))
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, D3=D3), tag=" int8 memory")


@idea(222)
def condensed_memory(t):
    """Condensed nearest neighbour (Hart): the memory keeps only the examples needed for the
    1-NN rule to classify the stored set; LR on all."""
    Ds = dist(t.xs, t.xs)
    n = len(t.xs)
    keep = torch.zeros(n, dtype=torch.bool)
    keep[0] = True
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if keep[i]:
                continue
            j = torch.where(keep)[0][Ds[i, keep].argmin()]
            if t.ys[j] != t.ys[i]:
                keep[i] = True
                changed = True
    kp = keep.double()
    w = lambda D, tau: torch.exp(-D / tau) * kp[None]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a), tag=f" CNN ({int(keep.sum())} kept)")


@idea(239)
def memory_from_family(t):
    """Stored examples of the same family's other tasks (same encoder, split 0) added to the
    memory as an unlabelled-for-this-task density bank: a second set of 16 readings of the
    neighbourhood density log Σw only (no labels), as a gate."""
    from mteb_extra_summary import family
    import glob
    import pathlib
    enc, task = enc_task(t)
    fam = family(task)
    import argparse
    others = []
    for f in sorted(glob.glob(str(pathlib.Path(__file__).parent / "cache" / "mteb" / ("" if enc == "bge" else enc + "/") / "*.npz"))):
        name = pathlib.Path(f).stem
        if name != task and family(name) == fam:
            others.append(name)
    others = others[:5]
    if not others:
        return ref_cands(t)
    xs = []
    for o in others:
        x = next(sslr.splits(argparse.Namespace(data="mteb", name=o if enc == "bge" else f"{enc}/{o}", split=0, runs=1)))[0]
        xs.append(torch.tensor(x[:300]))
    Xo = torch.cat(xs)

    def dens(xq):
        D = (2 - 2 * xq @ Xo.T).clamp_min(0)
        return torch.stack([torch.logsumexp(-D / LADDER[j], 1) for j in (6, 10, 14)], 1)
    gs, gv, gt = dens(t.xs), dens(t.xv), dens(t.xt)
    mu, sd = gs.mean(0), gs.std(0) + 1e-9
    g3 = ((gs - mu) / sd, (gv - mu) / sd, (gt - mu) / sd)
    cand = []
    for a in BACKOFF:
        c, _ = fit_score_x(t, *(gated(F, g) for F, g in zip(t.F(a), g3)), len(LADDER), GRID16,
                           f" a={a:g} family density gate")
        cand += c
    return cand


# ---------------------------------------------------------------- cascades and misc

@idea(139)
def cascade(t):
    """Readings only where LR is uncertain: the chosen reference model's prediction where the
    validation-chosen LR's entropy exceeds a threshold (chosen on validation among the
    10 … 90 % quantiles), LR's elsewhere."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    _, Fv, Ft = t.F(a)
    ps, pv, pt = lr_probs(t)
    with torch.no_grad():
        Rv, Rt = torch.softmax(m(t.xv, Fv)[gi], -1), torch.softmax(m(t.xt, Ft)[gi], -1)
    H = lambda P: -(P * torch.log(P.clamp_min(1e-12))).sum(1)
    hv, ht = H(pv), H(pt)
    nl = lambda P, y: float(-torch.log2(P.gather(1, y[:, None]).clamp_min(1e-12)).mean())
    out = []
    for q in np.linspace(0, 1, 11):
        th = float(torch.quantile(hv, float(q)))
        Qv = torch.where((hv >= th)[:, None], Rv, pv)
        Qt = torch.where((ht >= th)[:, None], Rt, pt)
        out.append((nl(Qv, t.yv), nl(Qt, t.yt), float((Qt.argmax(1) == t.yt).double().mean()),
                    cand[g][3] + f" cascade q={q:.1f}"))
    return out


@idea(77)
def encoder_gate(t):
    """Different gate priors per encoder: on MiniLM the reference whenever validation does
    not favour LR by > 1 se; on BGE LR unless the reference wins by > 1 se (cache based)."""
    enc, _ = enc_task(t)
    c = cache(t)
    rv, lv = NL(c["ref_v"]), NL(c["lr_v"])
    gr, gl = int(np.argmin(rv.mean(1))), int(np.argmin(lv.mean(1)))
    d = lv[gl] - rv[gr]
    se = d.std() / np.sqrt(len(d)) + 1e-12
    use_ref = d.mean() > -se if enc == "minilm" else d.mean() > se
    if use_ref:
        return [(float(rv[gr].mean()), float(NL(c["ref_t"][gr]).mean()), None, f"{c['ref_tag'][gr]} ({enc} gate)")]
    return [(float(lv[gl].mean()), float(NL(c["lr_t"][gl]).mean()), None, f"LR ({enc} gate)")]


@idea(188)
def backoff_from_n(t):
    """Backoff strength set from task size: a = 3/n (0.004 at 750, 0.02 at 150) instead of
    the {0.001, 0.003} choice."""
    a = 3.0 / len(t.xs)
    c, _ = fit_score(t, *t.F(a), GRID16, f" a={a:.3g} (3/n)", coef="shared")
    return c


@idea(171)
def learned_tau_early_stop(t):
    """Learned temperatures (as 20) fitted with at most 50 L-BFGS iterations (early stopping)."""
    orig = torch.optim.LBFGS

    class Short(orig):
        def __init__(self, params, **kw):
            kw["max_iter"] = 50
            super().__init__(params, **kw)
    torch.optim.LBFGS = Short
    try:
        return learned_tau_warm(t)
    finally:
        torch.optim.LBFGS = orig


@idea(170)
def alternating_tau(t):
    """Alternating fit: τ fixed at the 3 adaptive levels, fit c and W; then the best single
    multiplicative shift of all three τ (½ … 2) on the stored LOO likelihood of the fitted
    model; refit. Two rounds."""
    c0 = 0.17 * d1_median(t)
    out = []
    shift = 1.0
    for rnd in range(2):
        taus = c0 * shift * np.array([0.5, 1, 2])
        res = []
        for a in BACKOFF:
            c, m = fit_score(t, *t.F(a, taus), GRID16, f" a={a:g} alt round {rnd} shift {shift:.2g}", coef="shared")
            res.append((a, c, m))
        out += [x for _, c, _ in res for x in c]
        bi = int(np.argmin([min(x[0] for x in c) for _, c, _ in res]))
        a, cands, m = res[bi]
        gbest = int(np.argmin([x[0] for x in cands]))
        scores = []
        for s in 2.0 ** np.linspace(-1, 1, 9):
            Fs = t.F(a, c0 * shift * s * np.array([0.5, 1, 2]))[0]
            with torch.no_grad():
                b = float(sslr.bits(m(t.xs, Fs)[gbest:gbest + 1], t.ys, False).mean())
            scores.append((b, s))
        shift *= min(scores)[1]
    return out


@idea(172)
def hypergradient_tau(t):
    """Three temperatures chosen to minimize validation bits by finite-difference descent
    on a shared log-shift of 0.17·d₁·{½, 1, 2} (5 evaluations), each evaluation a grid fit."""
    c0 = 0.17 * d1_median(t)
    out = []
    for s in (0.5, 0.71, 1.0, 1.41, 2.0):
        taus = c0 * s * np.array([0.5, 1, 2])
        for a in BACKOFF:
            c, _ = fit_score(t, *t.F(a, taus), [(C, Cu, 1.5) for C in sslr.CS_READ_LOW for Cu in (0.1, 1)],
                             f" a={a:g} shift {s:g}", coef="shared")
            out += c
    return out


@idea(121)
def stagewise(t):
    """Stage-wise: LR fitted first (validation-chosen C) and frozen; then only c and b fitted
    on top of its logits (b + W_LR x + Σ c F)."""
    grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    lr = sslr.fit(t.xs, t.ys, None, grid, False, t.K)
    g = int(np.argmin([v[0] for v in sslr.score(lr, t.xv, None, t.yv, False)]))
    Wl, bl = lr.W[g].detach(), lr.b[g].detach()

    class M(sslr.SSLR):
        def __init__(s, G):
            super().__init__(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
            del s._parameters["W"]
            s.W = None

        def forward(s, x, F):
            return (s.b[:, None, :] + (x @ Wl + bl)[None] + torch.einsum("nkl,gl->gnk", F, s.c))

        def penalty(s):
            return (s.b ** 2).sum(1)
    grid2 = [(1.0, Cu, T) for Cu in sslr.CU for T in (1.25, 1.5)]
    return grid_model(t, lambda G, Fs: M(G), tag=" stage-wise", grid=grid2)


@idea(127)
def boosted_trees(t):
    """Gradient boosting (sklearn HistGradientBoosting) on [K × 16 readings, 32 PCs], depth
    3, early stopping on an internal split; learning rate chosen on validation (0.03, 0.1)."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, "GBT (single class)")]
    from sklearn.ensemble import HistGradientBoostingClassifier
    mu = t.xs.mean(0)
    V = torch.linalg.svd(t.xs - mu, full_matrices=False).Vh[:32]
    out = []
    for a in BACKOFF[:1]:
        F3 = t.F(a)
        feats = [torch.cat([F.reshape(len(F), -1), (x - mu) @ V.T], 1).cpu().numpy()
                 for F, x in zip(F3, (t.xs, t.xv, t.xt))]
        for lr in (0.03, 0.1):
            m = HistGradientBoostingClassifier(learning_rate=lr, max_depth=3, max_iter=300,
                                               early_stopping=True, random_state=0)
            m.fit(feats[0], t.ys.cpu().numpy())
            def nl(X, y):
                P = np.full((len(X), t.K), 1e-12)
                P[:, m.classes_] = m.predict_proba(X)
                P = 0.99 * P + 0.01 / t.K
                yy = y.cpu().numpy()
                return float(-np.log2(P[np.arange(len(yy)), yy]).mean()), float((P.argmax(1) == yy).mean())
            vb, _ = nl(feats[1], t.yv)
            tb, acc = nl(feats[2], t.yt)
            out.append((vb, tb, acc, f"GBT lr={lr} a={a:g}"))
    return out


@idea(131)
def readings_only(t):
    """Bias-only readings model: no W (the readings and a class bias), same level grid."""
    class M(sslr.SSLR):
        def __init__(s, G):
            super().__init__(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
            del s._parameters["W"]
            s.W, s.use_x = None, False
    grid2 = [(1.0, Cu, T) for Cu in sslr.CU for T in (1.25, 1.5)]
    return grid_model(t, lambda G, Fs: M(G), tag=" readings only", grid=grid2)


@idea(97)
def class_mahalanobis(t):
    """A class-conditional Gaussian bank: per class, log N(x; μ_k, Σ_k) with Σ_k a shrunk
    covariance in the top-32 PCs (soft QDA), as one extra column per model (log-softmaxed)."""
    mu0 = t.xs.mean(0)
    V = torch.linalg.svd(t.xs - mu0, full_matrices=False).Vh[:32]
    d = len(V)
    P = lambda x: (x - mu0) @ V.T
    zs = P(t.xs)
    pooled = torch.cov(zs.T)
    params = []
    for k in range(t.K):
        z = zs[t.ys == k]
        m = z.mean(0) if len(z) else torch.zeros(d)
        S = (torch.cov(z.T) if len(z) > 2 else pooled) * 0.5 + 0.5 * pooled + 1e-4 * torch.eye(d)
        params.append((m, torch.linalg.inv(S), torch.logdet(S)))

    def col(x):
        z = P(x)
        ll = torch.stack([-0.5 * (((z - m) @ Si) * (z - m)).sum(1) - 0.5 * ld for m, Si, ld in params], 1)
        return torch.log_softmax(ll, 1)[:, :, None]
    C3 = (col(t.xs), col(t.xv), col(t.xt))

    def F(a):
        return tuple(torch.cat([X, c], 2) for X, c in zip(t.F(a), C3))
    return with_penalty(t, sslr.SSLR.level_penalty, " +QDA column", F=F)


@idea(163)
def newton_small(t):
    """Tasks under 400 stored examples: the reference grid with L-BFGS replaced by a longer,
    tighter run (history 50, 3000 iterations) as a stand-in for an exact Newton fit; others
    the reference."""
    if len(t.xs) >= 400:
        return ref_cands(t)
    orig = torch.optim.LBFGS

    class Long(orig):
        def __init__(self, params, **kw):
            kw["max_iter"], kw["history_size"] = 3000, 50
            super().__init__(params, **kw)
    torch.optim.LBFGS = Long
    try:
        cand = []
        for a in BACKOFF:
            c, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} long fit", coef="shared")
            cand += c
        return cand
    finally:
        torch.optim.LBFGS = orig
