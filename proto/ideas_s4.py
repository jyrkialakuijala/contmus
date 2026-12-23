"""Batch 4 of the improvement ideas (research/improvements.md): selection by CV, post-hoc
strength, parametrized level weights, gates on local features, stacking, memory changes
and ladder shapes. Registered into ideas.IDEAS; run through ideas.py as before."""
import json
import pathlib

import numpy as np
import torch

import sslr
from ideas import (BACKOFF, GRID16, LADDER, dist, fit_score, gated, idea, knn_dist, lr_probs,
                   readings_d, ref_cands, reference, cached_choice, transformed, with_penalty)

HERE = pathlib.Path(__file__).parent


# ---------------------------------------------------------------- generic fitting helpers

def fit_model(t, m, Fs, grid, pen=None, x=None, y=None):
    """sslr.fit's objective and optimizer for any SSLR-like model m (G = len(grid))."""
    x = t.xs if x is None else x
    y = t.ys if y is None else y
    n = len(x)
    lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in grid])
    lam_u = torch.tensor([1.0 / (2.0 * Cu * n) for _, Cu, _ in grid])
    target = torch.tensor([T for _, _, T in grid])
    opt = torch.optim.LBFGS([p for p in m.parameters() if p.requires_grad], lr=1.0, max_iter=1500,
                            tolerance_grad=1e-9, tolerance_change=1e-13, history_size=20,
                            line_search_fn="strong_wolfe")
    pen = pen or (lambda m, target: m.level_penalty(target))

    def closure():
        opt.zero_grad()
        loss = (sslr.bits(m(x, Fs), y, False).mean(1) * sslr.LN2 + lam * m.penalty()
                + lam_u * pen(m, target)).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return m


def score_model(t, m, Fv, Ft, grid, tag):
    vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
    return [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g}" + tag)
            for (C, Cu, T), (vb, _), (tb, acc) in zip(grid, vs, ts)]


def grid_model(t, make, F=None, pen=None, tag="", grid=GRID16):
    """For each backoff: m = make(G, Fs), fitted on the grid and scored."""
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = F(a) if F else t.F(a)
        m = fit_model(t, make(len(grid), Fs), Fs, grid, pen)
        cand += score_model(t, m, Fv, Ft, grid, f" a={a:g}" + tag)
    return cand


def d1_median(t):
    return float(knn_dist(t.xs, t.xs, (1,), loo=True)[:, 0].median())


def peak_index(t):
    """Ladder level nearest to 0.17·d₁."""
    return int(np.argmin(np.abs(np.log(LADDER) - np.log(0.17 * d1_median(t)))))


def sum_only(m, target):
    """R(Σc − 1)² alone (for models whose shape is already parametrized)."""
    return sslr.SUM_RATIO * (m.c.sum(-1) - 1.0) ** 2


class ParamC(sslr.SSLR):
    """Shared-c SSLR whose c is a function of other parameters (self.c_of())."""

    def __init__(self, G, dim, K, L):
        super().__init__(G, dim, K, L, coef="shared")
        del self._parameters["c"]

    @property
    def c(self):
        return self.c_of()


# ---------------------------------------------------------------- population c vectors

def cvecs(exclude):
    """The 500 stored c vectors (results/sslr/cvec_*.json) without those of task `exclude`."""
    task = exclude.split("/")[-1]
    out = []
    for enc in ("bge", "minilm"):
        out += [r["c"] for r in json.load(open(HERE / "results" / "sslr" / f"cvec_{enc}.json"))
                if r["task"] != task]
    return np.array(out)


def atoms(t, k):
    """Signed NMF atoms (16, k) of [c⁺, c⁻] over the other tasks' vectors, and mean weights."""
    from sklearn.decomposition import NMF
    C = cvecs(t.name)
    X = np.concatenate([np.clip(C, 0, None), np.clip(-C, 0, None)], 1)
    m = NMF(k, init="nndsvda", max_iter=2000, random_state=0)
    W = m.fit_transform(X)
    D = (m.components_[:, :16] - m.components_[:, 16:]).T
    return torch.tensor(D), torch.tensor(W.mean(0))


# ---------------------------------------------------------------- 8. selection

def cv_top(t, folds, top=8, tag=" CV"):
    """Re-score the `top` validation-best reference settings on extra held-out folds of the
    1000 labelled examples (each fold: refit on the rest, batched per backoff), and select by
    the summed held-out bits including the original validation quarter."""
    cand, where = reference(t)
    order = np.argsort([c[0] for c in cand])[:top]
    xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
    total = {int(i): cand[i][0] * len(t.xv) for i in order}
    N = len(t.xv)
    for held in folds:
        keep = np.setdiff1d(np.arange(len(xa)), held)
        held, keep = torch.tensor(held), torch.tensor(keep)
        xs, ys, xh, yh = xa[keep], ya[keep], xa[held], ya[held]
        Ys = torch.nn.functional.one_hot(ys, t.K).double()
        for a in BACKOFF:
            idx = [int(i) for i in order if where[i][0] == a]
            if not idx:
                continue
            grid = [GRID16[where[i][1]] for i in idx]
            Fs = sslr.readings(xs, xs, Ys, LADDER, a, False, self_loo=True)
            Fh = sslr.readings(xh, xs, Ys, LADDER, a, False)
            m = sslr.fit(xs, ys, Fs, grid, False, t.K, coef="shared")
            for i, (b, _) in zip(idx, sslr.score(m, xh, Fh, yh, False)):
                total[i] += b * len(held)
        N += len(held)
    return [(total[int(i)] / N, cand[i][1], cand[i][2], cand[i][3] + tag) for i in order]


@idea(141)
def cv_selection(t):
    """4-fold CV selection among the 8 validation-best reference settings: the original
    validation quarter plus 3 folds cut from the stored part."""
    ns = len(t.xs)
    rest = np.random.default_rng(77).permutation(ns)
    return cv_top(t, [np.sort(rest[f::3]) for f in range(3)], tag=" 4-fold CV (top 8)")


@idea(142)
def mc_cv_selection(t):
    """Monte Carlo CV among the 8 validation-best settings: 4 random 250-example held-out
    sets from the 1000 labelled examples, plus the original validation quarter."""
    n = len(t.xs) + len(t.xv)
    folds = [np.sort(np.random.default_rng(100 + r).permutation(n)[:len(t.xv)]) for r in range(4)]
    return cv_top(t, folds, tag=" MC-CV (top 8)")


# ---------------------------------------------------------------- 4. nesting LR, post hoc

@idea(62)
def continuous_strength(t):
    """The chosen reference model with its readings term scaled by λ ∈ {0, 0.05, …, 1.5}
    (no refit); λ chosen on validation (λ = 1 is the reference)."""
    cand, where = reference(t)
    g = int(np.argmin([c[0] for c in cand]))
    a, gi, m = where[g]
    _, Fv, Ft = t.F(a)
    out = []
    with torch.no_grad():
        def parts(x, F):
            z = m(x, F)[gi]
            r = torch.einsum("nkl,l->nk", F, m.c[gi])
            return z - r, r
        lv, rv = parts(t.xv, Fv)
        lt, rt = parts(t.xt, Ft)
        for lam in np.arange(0, 1.501, 0.05):
            bv = sslr.bits((lv + lam * rv)[None], t.yv, False).mean()
            zt = lt + lam * rt
            out.append((float(bv), float(sslr.bits(zt[None], t.yt, False).mean()),
                        float((zt.argmax(1) == t.yt).double().mean()), cand[g][3] + f" λ={lam:.2f}"))
    return out


# ---------------------------------------------------------------- 2. parametrized c

@idea(21)
def dictionary_c(t):
    """c = D α with 3 signed NMF atoms learned from the other tasks' c vectors (leave this
    task out); 3 free numbers per model under the reference level penalty."""
    D, w0 = atoms(t, 3)

    def make(G, Fs):
        class M(ParamC):
            def __init__(s):
                super().__init__(G, t.xs.shape[1], t.K, len(LADDER))
                s.alpha = torch.nn.Parameter(w0.expand(G, -1).clone())

            def c_of(s):
                return s.alpha @ D.T
        return M()
    return grid_model(t, make, tag=" c=Dα k=3")


@idea(22)
def dictionary_prior(t):
    """16 free weights; the size target replaced by μ‖c − D α‖² (α free, D = 3 signed
    NMF atoms of the other tasks); μ = 1 (T = 1.25 slot) or 10 (T = 1.5 slot)."""
    D, w0 = atoms(t, 3)

    def make(G, Fs):
        m = sslr.SSLR(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
        m.alpha = torch.nn.Parameter(w0.expand(G, -1).clone())
        return m

    def pen(m, target):
        mu = torch.where(target > 1.3, 10.0, 1.0)
        return sslr.SUM_RATIO * (m.c.sum(-1) - 1) ** 2 + mu * ((m.c - m.alpha @ D.T) ** 2).sum(-1)
    return grid_model(t, make, pen=pen, tag=" dict prior")


@idea(25)
def population_prior(t):
    """16 free weights; the size target replaced by a Gaussian prior from the other tasks'
    c vectors: κ (c − μ)ᵀ (Σ + 0.01 I)⁻¹ (c − μ), κ = 0.03 (T = 1.25 slot) or 0.3."""
    C = torch.tensor(cvecs(t.name))
    mu = C.mean(0)
    P = torch.linalg.inv(torch.cov(C.T) + 0.01 * torch.eye(16))

    def pen(m, target):
        k = torch.where(target > 1.3, 0.3, 0.03)
        d = m.c - mu
        return sslr.SUM_RATIO * (m.c.sum(-1) - 1) ** 2 + k * torch.einsum("gi,ij,gj->g", d, P, d)
    return grid_model(t, lambda G, Fs: sslr.SSLR(G, t.xs.shape[1], t.K, len(LADDER), coef="shared"),
                      pen=pen, tag=" population prior")


@idea(8)
def continuous_mixture(t):
    """c_j = g·[N(j; μ, σ) − δ·N(j; μ, wσ)] over level index j: centre, width, surround depth
    and width, gain (5 numbers); Σc pulled to 1. Start: μ at the 0.17·d₁ level, σ = 1, w = 4,
    δ = 0.1 (T = 1.25 slot) or 0.3 (T = 1.5 slot)."""
    j = torch.arange(16, dtype=torch.float64)
    p0 = float(peak_index(t))

    def make(G, Fs):
        class M(ParamC):
            def __init__(s):
                super().__init__(G, t.xs.shape[1], t.K, len(LADDER))
                s.mu = torch.nn.Parameter(torch.full((G, 1), p0))
                s.ls = torch.nn.Parameter(torch.zeros(G, 1))
                s.lw = torch.nn.Parameter(torch.full((G, 1), float(np.log(3.0))))
                s.dep = torch.nn.Parameter(torch.tensor([0.1 if T < 1.3 else 0.3 for _, _, T in GRID16])[:, None])
                s.gain = torch.nn.Parameter(torch.ones(G, 1))

            def c_of(s):
                sig = torch.exp(s.ls)
                wide = sig * (1 + torch.exp(s.lw))
                g = lambda sd: torch.exp(-(j - s.mu) ** 2 / (2 * sd ** 2)) / sd
                return s.gain * (g(sig) - s.dep * g(wide))
        return M()
    return grid_model(t, make, pen=sum_only, tag=" 5-param profile")


@idea(23)
def shifted_shape(t):
    """c_j = g · s(j − Δ): one population shape s (the other tasks' c vectors aligned at their
    peak and averaged), shifted by a continuous Δ (linear interpolation) with gain g."""
    C = cvecs(t.name)
    acc, cnt = np.zeros(31), np.zeros(31)
    for c in C:
        p = int(np.argmax(c))
        acc[15 - p:31 - p] += c
        cnt[15 - p:31 - p] += 1
    shape = torch.tensor(acc / np.maximum(cnt, 1))
    shape = shape / shape.sum()
    j = torch.arange(16, dtype=torch.float64)
    p0 = float(peak_index(t))

    def make(G, Fs):
        class M(ParamC):
            def __init__(s):
                super().__init__(G, t.xs.shape[1], t.K, len(LADDER))
                s.shift = torch.nn.Parameter(torch.full((G, 1), p0))
                s.gain = torch.nn.Parameter(torch.ones(G, 1))

            def c_of(s):
                u = (j - s.shift + 15).clamp(0, 30)
                lo = u.floor().long().clamp(max=29)
                f = u - lo
                return s.gain * (shape[lo] * (1 - f) + shape[lo + 1] * f)
        return M()
    return grid_model(t, make, pen=sum_only, tag=" shifted shape")


# ---------------------------------------------------------------- gates on local features

def kernel_stats(t, fn, levels=(6, 10, 14)):
    """fn(lw) → (nq,) per level, from the log kernel weights lw = −d/τ (self excluded);
    standardized on the stored points and returned for (s, v, t) as (n, len(levels))."""
    def f(D, loo):
        out = []
        for j in levels:
            lw = -D / LADDER[j]
            if loo:
                lw = lw.clone().fill_diagonal_(-float("inf"))
            out.append(fn(lw))
        return torch.stack(out, 1)
    gs = f(dist(t.xs, t.xs), True)
    mu, sd = gs.mean(0), gs.std(0) + 1e-9
    z = lambda g: ((g - mu) / sd).clamp(-3, 3)          # clipped: no extrapolation of the gate
    return z(gs), z(f(dist(t.xv, t.xs), False)), z(f(dist(t.xt, t.xs), False))


def gate_on(t, g3, tag):
    cand = []
    for a in BACKOFF:
        F3 = t.F(a)
        from ideas import fit_score_x
        c, _ = fit_score_x(t, *(gated(F, g) for F, g in zip(F3, g3)), len(LADDER), GRID16,
                           f" a={a:g}" + tag)
        cand += c
    return cand


@idea(104)
def neff_gate(t):
    """Level weights that move with the effective neighbour count log n_eff = log (Σw)²/Σw²
    at τ ≈ 0.04, 0.16, 0.64 (48 extra weights, L2-pulled to 0)."""
    g = kernel_stats(t, lambda lw: 2 * torch.logsumexp(lw, 1) - torch.logsumexp(2 * lw, 1))
    return gate_on(t, g, " n_eff gate")


@idea(105)
def density_gate(t):
    """Level weights that move with the local density log Σw at τ ≈ 0.04, 0.16, 0.64."""
    g = kernel_stats(t, lambda lw: torch.logsumexp(lw, 1))
    return gate_on(t, g, " density gate")


@idea(30)
def agreement_gate(t):
    """Level weights that move with whether the cold, peak and broad readings agree: the
    number of agreeing argmax pairs among levels 4, 9, 14 (one feature, 16 extra weights)."""
    def feats(F):
        am = F[:, :, [4, 9, 14]].argmax(1)
        return ((am[:, 0] == am[:, 1]).double() + (am[:, 1] == am[:, 2]).double()
                + (am[:, 0] == am[:, 2]).double())[:, None]
    cand = []
    for a in BACKOFF:
        F3 = t.F(a)
        g = [feats(F) for F in F3]
        mu, sd = g[0].mean(0), g[0].std(0) + 1e-9
        from ideas import fit_score_x
        c, _ = fit_score_x(t, *(gated(F, (x - mu) / sd) for F, x in zip(F3, g)), len(LADDER), GRID16,
                           f" a={a:g} agreement gate")
        cand += c
    return cand


@idea(31)
def margin_gate(t):
    """Level weights that move with the LR margin (top-1 minus top-2 probability; out-of-fold
    for stored points)."""
    ps, pv, pt = lr_probs(t)
    def m(P):
        if P.shape[1] < 2:
            return torch.ones(len(P), 1, dtype=P.dtype, device=P.device)
        s = torch.sort(P, 1).values
        return (s[:, -1] - s[:, -2])[:, None]
    gs, gv, gt = m(ps), m(pv), m(pt)
    mu, sd = gs.mean(0), gs.std(0) + 1e-9
    return gate_on(t, ((gs - mu) / sd, (gv - mu) / sd, (gt - mu) / sd), " margin gate")


# ---------------------------------------------------------------- stacking

@idea(69)
def stacking(t):
    """Stacked generalization: z = b + β log p_LR(x) + Σ c_j log p_j(x), with p_LR out-of-fold
    on the stored points (validation-chosen C); no W. β starts at 1, pulled to 1; c under the
    reference level penalty; C_c × T × a grid (12 models)."""
    ps, pv, pt = lr_probs(t)
    L = len(LADDER)
    grid = [(1.0, Cu, T) for Cu in sslr.CU for T in (1.25, 1.5)]

    class M(sslr.SSLR):
        def __init__(s, G):
            super().__init__(G, t.xs.shape[1], t.K, L, coef="shared")
            del s._parameters["W"]
            s.W, s.use_x = None, False
            s.beta = torch.nn.Parameter(torch.ones(G))

        def forward(s, x, F):
            return super().forward(x, F[:, :, :L]) + s.beta[:, None, None] * F[:, :, L][None]

        def penalty(s):
            return (s.b ** 2).sum(1) + ((s.beta - 1) ** 2)

    cand = []
    for a in BACKOFF:
        F = [torch.cat([X, torch.log(P.clamp_min(1e-12))[:, :, None]], 2)
             for X, P in zip(t.F(a), (ps, pv, pt))]
        m = fit_model(t, M(len(grid)), F[0], grid)
        cand += score_model(t, m, F[1], F[2], grid, f" a={a:g} stacked")
    return cand


# ---------------------------------------------------------------- metric / memory

@idea(182)
def template_projection(t):
    """Readings on embeddings with their component along the stored mean direction removed
    (the shared template direction), renormalized; LR unchanged."""
    def f(x, t):
        u = t.xs.mean(0)
        u = u / u.norm()
        return x - (x @ u)[:, None] * u
    return transformed(t, f)


def readings_w(D, Ys, ew, taus, a, loo=False):
    """Readings with per-stored-example weights ew: p = (Σ ew k y + aπ)/(Σ ew k + a)."""
    prior = (Ys.sum(0) + 0.5) / (len(Ys) + 0.5 * Ys.shape[1])
    if loo:
        if D.shape[0] != D.shape[1]:
            raise ValueError(f"readings_w: loo needs a square distance matrix, got {D.shape}")
        prior = sslr.loo_prior(Ys)
    out = []
    for tau in taus:
        w = torch.exp(-D / tau) * ew[None]
        if loo:
            w = w - torch.diag(torch.diag(w))
        out.append(torch.log(((w @ Ys + a * prior) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
    return torch.stack(out, 2)


@idea(224)
def example_weights(t):
    """A weight e^{u_i} per stored example, learned by the leave-one-out likelihood of the
    peak-level (0.17·d₁) kernel estimate with 0.1·mean(u²); the reference grid then reads
    with those weights."""
    j = peak_index(t)
    Ds = dist(t.xs, t.xs)
    k = torch.exp(-Ds / LADDER[j])
    k.fill_diagonal_(0.0)
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    u = torch.zeros(len(t.xs), requires_grad=True)
    opt = torch.optim.LBFGS([u], lr=1.0, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w = k * torch.exp(u)[None]
        p = (w @ t.Ys + 0.003 * sslr.loo_prior(t.Ys)) / (w.sum(1, keepdim=True) + 0.003)
        loss = -torch.log(p.gather(1, t.ys[:, None]).clamp_min(1e-12)).mean() + 0.1 * (u ** 2).mean()
        loss.backward()
        return loss
    opt.step(closure)
    ew = torch.exp(u.detach())

    def F(a):
        return (readings_w(Ds, t.Ys, ew, LADDER, a, True), readings_w(dist(t.xv, t.xs), t.Ys, ew, LADDER, a),
                readings_w(dist(t.xt, t.xs), t.Ys, ew, LADDER, a))
    return grid_model(t, lambda G, Fs: sslr.SSLR(G, t.xs.shape[1], t.K, len(LADDER), coef="shared"),
                      F=F, tag=f" example weights (min {float(ew.min()):.2f})")


def label_propagation(t, xs_all, Y0, tau, k=10, alpha=0.9, iters=30):
    """Zhou et al. label spreading on a symmetric kNN graph with weights exp(−d/τ)."""
    D = dist(xs_all, xs_all)
    D.fill_diagonal_(float("inf"))
    W = torch.exp(-D / tau)
    keep = torch.zeros_like(W, dtype=torch.bool)
    keep.scatter_(1, torch.topk(-D, k, 1).indices, True)
    W = W * (keep | keep.T)
    dinv = 1 / torch.sqrt(W.sum(1) + 1e-12)
    S = dinv[:, None] * W * dinv[None]
    Fm = Y0.clone()
    for _ in range(iters):
        Fm = alpha * S @ Fm + (1 - alpha) * Y0
    return Fm


@idea(234)
def label_prop_column(t):
    """Label spreading over the kNN graph of stored + validation + test points (k = 10,
    weights at the 0.17·d₁ level) as a 17th reading column (out-of-fold for stored points,
    5 folds), backed off to π, under the shared c."""
    xa = torch.cat([t.xs, t.xv, t.xt])
    ns, nv = len(t.xs), len(t.xv)
    tau = LADDER[peak_index(t)]
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    Y0 = torch.zeros(len(xa), t.K)
    Y0[:ns] = t.Ys
    full = label_propagation(t, xa, Y0, tau)
    oof = torch.zeros(ns, t.K)
    idx = np.random.default_rng(5).permutation(ns)
    for f in range(5):
        held = torch.tensor(np.sort(idx[f::5]))
        Yf = Y0.clone()
        Yf[held] = 0
        oof[held] = label_propagation(t, xa, Yf, tau)[held]

    def col(P, a):
        P = P.clamp_min(0)
        return torch.log(((P + a * prior) / (P.sum(1, keepdim=True) + a)).clamp_min(1e-12))[:, :, None]

    def F(a):
        Fs, Fv, Ft = t.F(a)
        return (torch.cat([Fs, col(oof, a)], 2), torch.cat([Fv, col(full[ns:ns + nv], a)], 2),
                torch.cat([Ft, col(full[ns + nv:], a)], 2))
    return with_penalty(t, sslr.SSLR.level_penalty, " +label spreading", F=F)


@idea(233)
def self_training(t):
    """Stage 1 fits the reference; validation and test queries it labels with p ≥ 0.9 join
    the memory with hard pseudo-labels. Stage 2 refits the grid on readings over stored +
    pseudo-labelled memory (a query never reads itself)."""
    cand, where = reference(t)
    g = int(np.argmin([c[0] for c in cand]))
    a0, gi, m = where[g]
    _, Fv0, Ft0 = t.F(a0)
    with torch.no_grad():
        P = torch.cat([torch.softmax(m(t.xv, Fv0)[gi], -1), torch.softmax(m(t.xt, Ft0)[gi], -1)])
    conf = P.max(1).values >= 0.9
    Yp = torch.nn.functional.one_hot(P.argmax(1), t.K).double() * conf[:, None]
    xm = torch.cat([t.xs, t.xv, t.xt])
    Ym = torch.cat([t.Ys, Yp])
    ns, nv = len(t.xs), len(t.xv)
    D = dist(xm, xm)
    D.fill_diagonal_(float("inf"))
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    mask = torch.cat([torch.ones(ns, dtype=torch.bool), conf])
    out = []
    for a in BACKOFF:
        def R(rows):
            res = []
            for tau in LADDER:
                w = torch.exp(-D[rows] / tau) * mask[None]
                res.append(torch.log(((w @ Ym + a * prior) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
            return torch.stack(res, 2)
        Fs, Fv, Ft = R(slice(0, ns)), R(slice(ns, ns + nv)), R(slice(ns + nv, None))
        c, _ = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g} self-trained ({int(conf.sum())} added)",
                         coef="shared")
        out += c
    return out


# ---------------------------------------------------------------- ladder shapes

@idea(50)
def box_ladder(t):
    """Box-kernel readings: the class shares of stored points within radius 4τ_j (16 radii),
    backed off to π; signed c over cumulative boxes is a piecewise-constant distance profile."""
    def R(D, a, loo=False):
        prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
        if loo:
            prior = sslr.loo_prior(t.Ys)
        out = []
        for tau in LADDER:
            w = (D < 4 * tau).double()
            if loo:
                w.fill_diagonal_(0.0)
            out.append(torch.log(((w @ t.Ys + a * prior) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)

    def F(a):
        return R(dist(t.xs, t.xs), a, True), R(dist(t.xv, t.xs), a), R(dist(t.xt, t.xs), a)
    return with_penalty(t, sslr.SSLR.level_penalty, " box kernel", F=F)


@idea(9)
def dense_peak_ladder(t):
    """15 levels: quarter octaves within ±1 octave of 0.17·d₁ (9) and single octaves at
    ±2, ±3, ±4 octaves (6)."""
    c0 = 0.17 * d1_median(t)
    ks = [-4, -3, -2] + [q / 4 for q in range(-4, 5)] + [2, 3, 4]
    taus = np.array([c0 * 2.0 ** k for k in ks])
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a, taus), GRID16, f" a={a:g} dense peak", coef="shared")
        cand += c
    return cand


@idea(67)
def peak_floor(t):
    """No positive level weight at τ_j < 0.1·d₁ (a stiff pull on those c_j > 0)."""
    cold = torch.tensor(LADDER < 0.1 * d1_median(t))
    old = sslr.SSLR.level_penalty

    def pen(self, target):
        return old(self, target) + 1e4 * ((torch.relu(self.c) * cold) ** 2).sum(-1)
    return with_penalty(t, pen, f" floor ({int(cold.sum())} levels)")


# ---------------------------------------------------------------- 7. finer C

@idea(122)
def finer_c(t):
    """The reference's candidates plus its chosen setting with C × {0.5, 0.71, 1, 1.41, 2}
    (same C_c, T, backoff; fitted together); validation picks."""
    a, gi = cached_choice(t)
    C, Cu, T = GRID16[gi]
    grid = [(C * f, Cu, T) for f in (0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0)]
    c, _ = fit_score(t, *t.F(a), grid, f" a={a:g} finer C", coef="shared")
    return ref_cands(t) + c
