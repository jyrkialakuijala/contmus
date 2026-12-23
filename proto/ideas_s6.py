"""Batch 6 of the improvement ideas: default and family-based selection, convex level
weights, memory deduplication, rank bands, adapters and diffusion distances, kernel
shapes with negative lobes, backoff schemes, warm starts, data augmentation."""
import glob
import json
import pathlib

import numpy as np
import torch

import sslr
from ideas import (BACKOFF, GRID16, LADDER, dist, fit_score, fit_score_x, gated, idea, knn_dist,
                   lr_probs, ref_cands, reference, cached_choice, transformed, with_penalty)
from ideas_s4 import ParamC, d1_median, fit_model, grid_model, peak_index, score_model
from ideas_s5 import NL, cache, chosen_model, kernel_readings, plain, prior_of
from mteb_extra_summary import family

HERE = pathlib.Path(__file__).parent
W = lambda D, tau: torch.exp(-D / tau)


def enc_task(t):
    return t.name.split("/") if "/" in t.name else ("bge", t.name)


def other_choices(t, same_family=False):
    """Chosen reference grid indices (0 … 95) of the other tasks' idea-0 caches, same
    encoder; optionally only tasks of the same family."""
    enc, task = enc_task(t)
    out = []
    for f in glob.glob(str(HERE / "results" / "ideas" / "0" / f"{enc}__*_s{t.split}.npz")):
        other = pathlib.Path(f).name[len(enc) + 2:-len(f"_s{t.split}.npz")]
        if other == task or (same_family and family(other) != family(task)):
            continue
        out.append(int(np.argmin(NL(np.load(f)["ref_v"]).mean(1))))
    return out


def default_first(t, choices, margin_se=2.0, tag=""):
    """The default setting (most common choice among `choices`) unless the validation-best
    one beats it by more than margin_se standard errors on validation (cache based)."""
    c = cache(t)
    ev = NL(c["ref_v"])
    if not choices:
        choices = [int(np.argmin(ev.mean(1)))]
    d = np.bincount(choices, minlength=len(ev)).argmax()
    b = int(np.argmin(ev.mean(1)))
    diff = ev[d] - ev[b]
    se = diff.std() / np.sqrt(len(diff)) + 1e-12
    g = b if diff.mean() > margin_se * se else d
    return [(float(ev[g].mean()), float(NL(c["ref_t"][g]).mean()), None,
             f"{c['ref_tag'][g]} ({'val-best' if g == b else 'default'}{tag})")]


@idea(157)
def default_first_rule(t):
    """Start from the global default (most common reference choice among the other tasks,
    same encoder); deviate only if validation gain exceeds 2 standard errors."""
    return default_first(t, other_choices(t), tag=" global")


@idea(73)
def family_default(t):
    """As 157 with the family default (most common choice among the same family's other
    tasks; the global default if the family has no other task)."""
    return default_first(t, other_choices(t, True) or other_choices(t), tag=" family")


@idea(144)
def shrink_to_family(t):
    """Selection by validation bits + 0.002·|log₂(C/C_family)|, C_family the median chosen C
    of the family's other tasks: pulls the choice of C towards the family (cache based)."""
    c = cache(t)
    ev = NL(c["ref_v"]).mean(1)
    ch = other_choices(t, True) or other_choices(t)
    Cs = np.array([GRID16[i % len(GRID16)][0] for i in range(len(ev))])
    Cf = np.median([GRID16[i % len(GRID16)][0] for i in ch])
    score = ev + 0.002 * np.abs(np.log2(Cs / Cf))
    g = int(np.argmin(score))
    return [(float(score[g]), float(NL(c["ref_t"][g]).mean()), None, f"{c['ref_tag'][g]} C_fam={Cf:g}")]


@idea(159)
def coarse_grid(t):
    """Selection over a coarser grid: every other C, C_c ∈ {0.1, 1}, T = 1.5, both backoffs
    (16 of the 96 candidates; cache based)."""
    Ckeep = set(sslr.CS_READ_LOW[1::2])
    keep = [i for i, (C, Cu, T) in enumerate(GRID16 * 2) if C in Ckeep and Cu in (0.1, 1) and T == 1.5]
    c = ref_cands(t)
    return [c[i] for i in keep]


# ---------------------------------------------------------------- convex level weights

@idea(161)
def convex_c(t):
    """A convex problem: Σc = 1 exactly (c = 1/L + P c̃) and a convex penalty on c: L2
    ‖c − 1/L‖² (T = 1.25 slot) or smoothed L1 Σ|c| (T = 1.5 slot)."""
    L = len(LADDER)
    Pm = torch.eye(L) - 1.0 / L

    def make(G, Fs):
        class M(ParamC):
            def __init__(s):
                super().__init__(G, t.xs.shape[1], t.K, L)
                s.ct = torch.nn.Parameter(torch.zeros(G, L))

            def c_of(s):
                return 1.0 / L + s.ct @ Pm
        return M()

    def pen(m, target):
        l2 = ((m.c - 1.0 / L) ** 2).sum(-1)
        l1 = torch.sqrt(m.c ** 2 + 1e-6).sum(-1)
        return torch.where(target > 1.3, l1, l2)
    return grid_model(t, make, pen=pen, tag=" convex")


# ---------------------------------------------------------------- memory

@idea(226)
def dedup_memory(t):
    """Near-duplicates (d < 10⁻³ to an earlier stored example) removed from the memory; LR
    still sees all."""
    Ds = dist(t.xs, t.xs)
    dup = (torch.triu(Ds < 1e-3, 1)).any(0).double()
    keep = 1 - dup
    w = lambda D, tau: torch.exp(-D / tau) * keep[None]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a),
                      tag=f" dedup ({int(dup.sum())} removed)")


@idea(57)
def rank_bands(t):
    """6 more columns: class shares among the neighbours ranked [k, 3k), k ∈ {1, 2, 4, 8, 16,
    32} (rank 0 = nearest), backed off to π; one shared c over 22 columns."""
    prior = prior_of(t)

    def bands(D, loo, a):
        D = D.clone()
        pr = sslr.loo_prior(t.Ys) if loo else prior
        if loo:
            D.fill_diagonal_(float("inf"))
        order = D.argsort(1)
        out = []
        for k in (1, 2, 4, 8, 16, 32):
            idx = order[:, k:3 * k]
            m = t.Ys[idx].sum(1)
            out.append(torch.log(((m + a * pr) / (m.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)

    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))

    def F(a):
        return tuple(torch.cat([X, bands(D, loo, a)], 2) for X, D, loo in zip(t.F(a), D3, (True, False, False)))
    return with_penalty(t, sslr.SSLR.level_penalty, " +rank bands", F=F)


# ---------------------------------------------------------------- metric

@idea(92)
def diagonal_adapter(t):
    """A learned diagonal metric: x' = normalize(s ⊙ x), s fitted by the leave-one-out
    likelihood of the peak-level kernel estimate on the stored set, pulled to 1."""
    tau = LADDER[peak_index(t)]
    s = torch.ones(t.xs.shape[1], requires_grad=True)
    eye = torch.eye(len(t.xs), dtype=torch.bool)
    prior = prior_of(t)
    opt = torch.optim.LBFGS([s], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
    n = lambda z: z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def closure():
        opt.zero_grad()
        z = n(t.xs * s)
        w = torch.exp(-(2 - 2 * z @ z.T).clamp_min(0) / tau).masked_fill(eye, 0.0)
        p = (w @ t.Ys + 0.003 * prior) / (w.sum(1, keepdim=True) + 0.003)
        loss = -torch.log(p.gather(1, t.ys[:, None]).clamp_min(1e-12)).mean() + 0.01 * ((s - 1) ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    sd = s.detach()
    return transformed(t, lambda x, t: x * sd)


@idea(100)
def diffusion_distance(t):
    """Readings on diffusion-map distances: the kNN graph (k = 10) of stored + validation +
    test points, 32 eigenvectors of the random-walk operator scaled by λ², squared Euclidean
    distance rescaled so its median nearest-neighbour distance matches the original."""
    xa = torch.cat([t.xs, t.xv, t.xt])
    D = dist(xa, xa)
    D.fill_diagonal_(float("inf"))
    tau = LADDER[peak_index(t)]
    Wm = torch.exp(-D / tau)
    keep = torch.zeros_like(Wm, dtype=torch.bool)
    keep.scatter_(1, torch.topk(-D, 10, 1).indices, True)
    Wm = Wm * (keep | keep.T)
    dg = Wm.sum(1) + 1e-12
    S = Wm / torch.sqrt(dg[:, None] * dg[None])
    lam, V = torch.linalg.eigh(S)
    lam, V = lam.flip(0)[1:33], V.flip(1)[:, 1:33]
    Psi = V / torch.sqrt(dg)[:, None] * lam ** 2
    Dd = torch.cdist(Psi, Psi) ** 2
    ns, nv = len(t.xs), len(t.xv)
    Dss = Dd[:ns, :ns].clone()
    Dss.fill_diagonal_(float("inf"))
    scale = d1_median(t) / float(Dss.min(1).values.median().clamp_min(1e-12))
    Dd = Dd * scale
    D3 = (Dd[:ns, :ns], Dd[ns:ns + nv, :ns], Dd[ns + nv:, :ns])
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, D3=D3), tag=" diffusion")


@idea(91)
def logit_space_metric(t):
    """Readings on distances between LR log-probability vectors (out-of-fold for stored points),
    rescaled so the median nearest-neighbour distance matches the original."""
    ps, pv, pt = lr_probs(t)
    zs, zv, zt = (torch.log(P.clamp_min(1e-6)) for P in (ps, pv, pt))
    Dss = torch.cdist(zs, zs) ** 2
    Dss.fill_diagonal_(float("inf"))
    scale = d1_median(t) / float(Dss.min(1).values.median().clamp_min(1e-12))
    D3 = (torch.cdist(zs, zs) ** 2 * scale, torch.cdist(zv, zs) ** 2 * scale, torch.cdist(zt, zs) ** 2 * scale)
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, D3=D3), tag=" logit metric")


@idea(84)
def multi_head(t):
    """3 random orthogonal 128-dimensional projections, each with its own 16 readings, next to
    the original 16 (64 columns, one shared c)."""
    g = torch.Generator(device="cpu").manual_seed(9)
    dim = t.xs.shape[1]
    heads = []
    for h in range(3):
        Q, _ = torch.linalg.qr(torch.randn(dim, 128, generator=g, dtype=torch.float64, device="cpu"))
        heads.append(Q.to(torch.get_default_device()))
    n = lambda z: z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
    D3s = [tuple(dist(n(x @ Q), n(t.xs @ Q)) for x in (t.xs, t.xv, t.xt)) for Q in heads]

    def F(a):
        parts = [t.F(a)] + [kernel_readings(t, W, a, D3=D3) for D3 in D3s]
        return tuple(torch.cat([p[i] for p in parts], 2) for i in range(3))
    return with_penalty(t, sslr.SSLR.level_penalty, " +3 heads", F=F)


@idea(125)
def rff_base(t):
    """The linear part on [x, 512 random Fourier features of x] (RBF at the median
    distance), under the same readings and penalties."""
    g = torch.Generator(device="cpu").manual_seed(4)
    dim = t.xs.shape[1]
    med = float(dist(t.xs, t.xs).median())
    Om = (torch.randn(dim, 512, generator=g, dtype=torch.float64, device="cpu") / np.sqrt(med / 2)).to(torch.get_default_device())
    ph = (torch.rand(512, generator=g, dtype=torch.float64, device="cpu") * 2 * np.pi).to(torch.get_default_device())
    f = lambda x: torch.cat([x, np.sqrt(2.0 / 512) * torch.cos(x @ Om + ph)], 1)
    xs, xv, xt = f(t.xs), f(t.xv), f(t.xt)
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        m = sslr.fit(xs, t.ys, Fs, GRID16, False, t.K, coef="shared")
        vs, ts = sslr.score(m, xv, Fv, t.yv, False), sslr.score(m, xt, Ft, t.yt, False)
        cand += [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g} a={a:g} +RFF")
                 for (C, Cu, T), (vb, _), (tb, acc) in zip(GRID16, vs, ts)]
    return cand


# ---------------------------------------------------------------- features of difficulty

@idea(138)
def neighbour_loss_gate(t):
    """Level weights that move with local difficulty: the peak-level kernel average of the
    stored neighbours' out-of-fold LR log loss."""
    ps, _, _ = lr_probs(t)
    loss = -torch.log(ps.gather(1, t.ys[:, None]).clamp_min(1e-12))[:, 0]
    tau = LADDER[peak_index(t)]

    def feat(D, loo):
        w = torch.exp(-D / tau)
        if loo:
            w.fill_diagonal_(0.0)
        return ((w @ loss) / (w.sum(1) + 1e-12))[:, None]
    gs, gv, gt = feat(dist(t.xs, t.xs), True), feat(dist(t.xv, t.xs), False), feat(dist(t.xt, t.xs), False)
    mu, sd = gs.mean(0), gs.std(0) + 1e-9
    g3 = ((gs - mu) / sd, (gv - mu) / sd, (gt - mu) / sd)
    cand = []
    for a in BACKOFF:
        c, _ = fit_score_x(t, *(gated(F, g) for F, g in zip(t.F(a), g3)), len(LADDER), GRID16,
                           f" a={a:g} difficulty gate")
        cand += c
    return cand


@idea(43)
def contrast_feature(t):
    """One extra column log p(τ_peak) − log p(τ_cold) (levels at 0.17·d₁ and τ ≈ 0.01) with its
    own L2-pulled weight."""
    j = peak_index(t)
    cand = []
    for a in BACKOFF:
        F3 = [torch.cat([X, (X[:, :, j] - X[:, :, 2])[:, :, None]], 2) for X in t.F(a)]
        c, _ = fit_score_x(t, *F3, len(LADDER), GRID16, f" a={a:g} +contrast")
        cand += c
    return cand


@idea(48)
def richardson_only(t):
    """The 16 levels replaced by one Richardson-extrapolated reading 2 log p(τ) − log p(2τ) at
    τ = 0.17·d₁ (one level; Σc pulled to 1 as before)."""
    tau = 0.17 * d1_median(t)
    cand = []
    for a in BACKOFF:
        F3 = [2 * X[:, :, :1] - X[:, :, 1:] for X in t.F(a, np.array([tau, 2 * tau]))]
        c, _ = fit_score(t, *F3, GRID16, f" a={a:g} Richardson", coef="shared")
        cand += c
    return cand


def signed_kernel_readings(t, wfun, a):
    """Readings with a kernel that may be negative: class masses clamped at 0 before the
    backoff."""
    prior = prior_of(t)

    def R(D, loo):
        out = []
        pr = sslr.loo_prior(t.Ys) if loo else prior
        for tau in LADDER:
            w = wfun(D, tau)
            if loo:
                w = w - torch.diag(torch.diag(w))
            m = (w @ t.Ys).clamp_min(0)
            out.append(torch.log(((m + a * pr) / (m.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)
    return R(dist(t.xs, t.xs), True), R(dist(t.xv, t.xs), False), R(dist(t.xt, t.xs), False)


@idea(44)
def mexican_hat(t):
    """A difference-of-exponentials kernel at each level, exp(−d/τ) − ½ exp(−d/4τ)·¼ ... written
    w = e^{−d/τ} − 0.125·e^{−d/(4τ)}: positive near, negative at mid distance (class masses
    clamped at 0)."""
    w = lambda D, tau: torch.exp(-D / tau) - 0.125 * torch.exp(-D / (4 * tau))
    return grid_model(t, plain(t), F=lambda a: signed_kernel_readings(t, w, a), tag=" Mexican hat")


@idea(47)
def fourth_order_kernel(t):
    """A fourth-order (bias-reducing) Gaussian kernel at each level: w = (3/2 − u/2)·e^{−u/2},
    u = d/τ (class masses clamped at 0)."""
    w = lambda D, tau: (1.5 - 0.5 * D / tau) * torch.exp(-D / (2 * tau))
    return grid_model(t, plain(t), F=lambda a: signed_kernel_readings(t, w, a), tag=" 4th-order")


# ---------------------------------------------------------------- backoff schemes

def custom_backoff(t, pfun, tag):
    """Readings p = pfun(m, S, a) from class masses m (n, K) and total S (n, 1), per level."""
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))

    def F(a):
        def R(D, loo):
            out = []
            for tau in LADDER:
                w = torch.exp(-D / tau)
                if loo:
                    w.fill_diagonal_(0.0)
                out.append(torch.log(pfun(w, w @ t.Ys, a).clamp_min(1e-12)))
            return torch.stack(out, 2)
        return R(D3[0], True), R(D3[1], False), R(D3[2], False)
    return grid_model(t, plain(t), F=F, tag=tag)


@idea(106)
def absolute_discounting(t):
    """Kneser–Ney-style absolute discounting: each class mass loses δ = 0.3 × the largest single
    kernel weight in the row (at least to 0); the freed mass goes to the backoff π."""
    prior = prior_of(t)

    def p(w, m, a):
        delta = 0.3 * w.max(1, keepdim=True).values
        md = (m - delta).clamp_min(0)
        S = m.sum(1, keepdim=True)
        return (md + (S - md.sum(1, keepdim=True) + a) * prior) / (S + a)
    return custom_backoff(t, p, " abs. discount")


@idea(110)
def witten_bell(t):
    """Witten–Bell backoff: backoff mass ∝ the number of classes seen among the neighbours
    (classes holding > 1 % of the row's mass), in units of the mean weight per effective
    neighbour."""
    prior = prior_of(t)

    def p(w, m, a):
        S = m.sum(1, keepdim=True)
        neff = S ** 2 / ((w * w).sum(1, keepdim=True) + 1e-300)
        Tn = (m > 0.01 * S).double().sum(1, keepdim=True)
        bo = Tn * S / neff.clamp_min(1e-12) + a
        return (m + bo * prior) / (S + bo)
    return custom_backoff(t, p, " Witten–Bell")


@idea(115)
def uniform_backoff(t):
    """Per-class backoff a_k ∝ 1/π_k, i.e. backoff to the uniform distribution instead of π."""
    u = torch.full((t.K,), 1.0 / t.K)
    return custom_backoff(t, lambda w, m, a: (m + a * u) / (m.sum(1, keepdim=True) + a), " uniform backoff")


@idea(244)
def confusion_backoff(t):
    """Backoff target per query: the out-of-fold LR confusion rows weighted by the query's LR
    prediction, Σ_k p_LR(k|x) P(true | LR says k)."""
    ps, pv, pt = lr_probs(t)
    pred = ps.argmax(1)
    Mc = torch.zeros(t.K, t.K)
    Mc.index_add_(0, pred, t.Ys)
    Mc = (Mc + prior_of(t)) / (Mc.sum(1, keepdim=True) + 1)
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))

    def F(a):
        def R(D, P, loo):
            q = P @ Mc
            out = []
            for tau in LADDER:
                w = torch.exp(-D / tau)
                if loo:
                    w.fill_diagonal_(0.0)
                out.append(torch.log(((w @ t.Ys + a * q) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
            return torch.stack(out, 2)
        return R(D3[0], ps, True), R(D3[1], pv, False), R(D3[2], pt, False)
    return grid_model(t, plain(t), F=F, tag=" confusion backoff")


@idea(120)
def learned_backoff(t):
    """Backoff a learned in the fit (log a a free parameter per model, started at 0.003),
    readings recomputed from the class masses inside the objective."""
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    prior = prior_of(t)

    def masses(D, loo):
        ms, ss = [], []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if loo:
                w.fill_diagonal_(0.0)
            ms.append(w @ t.Ys); ss.append(w.sum(1, keepdim=True))
        return torch.stack(ms, 2), torch.stack(ss, 2)
    M3 = [masses(D, loo) for D, loo in zip(D3, (True, False, False))]

    class M(sslr.SSLR):
        def __init__(s, G):
            super().__init__(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
            s.la = torch.nn.Parameter(torch.full((G,), float(np.log(0.003))))

        def forward(s, x, F):
            m, S = F
            a = torch.exp(s.la)[:, None, None, None]
            R = torch.log((m[None] + a * prior[None, None, :, None]) / (S[None] + a))
            z = s.b[:, None, :] + torch.einsum("nd,gdk->gnk", x, s.W)
            return z + torch.einsum("gnkl,gl->gnk", R, s.c)

    m = fit_model(t, M(len(GRID16)), M3[0], GRID16)
    la = torch.exp(m.la).detach().cpu().numpy()
    vs, ts = sslr.score(m, t.xv, M3[1], t.yv, False), sslr.score(m, t.xt, M3[2], t.yt, False)
    return [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g} a={a:.2g} learned")
            for (C, Cu, T), (vb, _), (tb, acc), a in zip(GRID16, vs, ts, la)]


@idea(225)
def label_trust(t):
    """A trust t_i ∈ (0, 1) per stored label (y_i' = t_i y_i + (1 − t_i) π), learned by the
    leave-one-out likelihood of the peak-level kernel estimate, pulled to t = 0.95."""
    j = peak_index(t)
    k = torch.exp(-dist(t.xs, t.xs) / LADDER[j])
    k.fill_diagonal_(0.0)
    prior = prior_of(t)
    u = torch.full((len(t.xs),), 3.0, requires_grad=True)
    opt = torch.optim.LBFGS([u], lr=1.0, max_iter=300, line_search_fn="strong_wolfe")

    def soft(u):
        tr = torch.sigmoid(u)[:, None]
        return tr * t.Ys + (1 - tr) * prior

    def closure():
        opt.zero_grad()
        p = (k @ soft(u) + 0.003 * prior) / (k.sum(1, keepdim=True) + 0.003)
        loss = -torch.log(p.gather(1, t.ys[:, None]).clamp_min(1e-12)).mean() + 0.01 * ((u - 3) ** 2).mean()
        loss.backward()
        return loss
    opt.step(closure)
    Ysoft = soft(u.detach())
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, Ys=Ysoft),
                      tag=f" label trust (min {float(torch.sigmoid(u).min()):.2f})")


# ---------------------------------------------------------------- optimization

@idea(136)
def warm_start_lr(t):
    """W and b started from plain LR at the same C (instead of 0) in every joint fit."""
    Cs = sorted({C for C, _, _ in GRID16})
    lr = sslr.fit(t.xs, t.ys, None, [(C, None, 0.0) for C in Cs], False, t.K)

    def make(G, Fs):
        m = sslr.SSLR(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
        with torch.no_grad():
            for g, (C, _, _) in enumerate(GRID16):
                i = Cs.index(C)
                m.W[g] = lr.W[i]
                m.b[g] = lr.b[i]
        return m
    return grid_model(t, make, tag=" warm start")


@idea(174)
def lbfgs_longer(t):
    """The reference grid with L-BFGS history 100 (not 20) and at most 5000 iterations (not
    1500): are the fits unconverged?"""
    orig = torch.optim.LBFGS

    class Long(orig):
        def __init__(self, params, **kw):
            kw["max_iter"], kw["history_size"] = 5000, 100
            super().__init__(params, **kw)
    torch.optim.LBFGS = Long
    try:
        cand = []
        for a in BACKOFF:
            c, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} long L-BFGS", coef="shared")
            cand += c
    finally:
        torch.optim.LBFGS = orig
    return cand


# ---------------------------------------------------------------- augmentation

@idea(149)
def embedding_noise(t):
    """Two noisy copies of each stored example in the fit (noise with expected ‖ε‖² = ¼ d₁,
    readings of the copies = the original's), the memory unchanged."""
    g = torch.Generator(device="cpu").manual_seed(2)
    dim = t.xs.shape[1]
    sd = np.sqrt(0.25 * d1_median(t) / dim)
    noise = [(sd * torch.randn(t.xs.shape, generator=g, dtype=torch.float64, device="cpu")).to(torch.get_default_device())
             for _ in range(2)]
    xa = torch.cat([t.xs] + [t.xs + e for e in noise])
    ya = t.ys.repeat(3)
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        m = sslr.fit(xa, ya, Fs.repeat(3, 1, 1), GRID16, False, t.K, coef="shared")
        vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
        cand += [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g} a={a:g} noise ×3")
                 for (C, Cu, T), (vb, _), (tb, acc) in zip(GRID16, vs, ts)]
    return cand


@idea(150)
def mixup(t):
    """Mixup: 750 extra examples λx_i + (1 − λ)x_j with soft labels and mixed readings
    (λ ~ Beta(0.4, 0.4)) next to the originals, fitted with soft-label cross-entropy."""
    rng = np.random.default_rng(6)
    n = len(t.xs)
    i, j = rng.integers(0, n, n), rng.integers(0, n, n)
    lam = torch.tensor(rng.beta(0.4, 0.4, n))[:, None]
    I, J = torch.tensor(i), torch.tensor(j)
    xm = torch.cat([t.xs, lam * t.xs[I] + (1 - lam) * t.xs[J]])
    Ym = torch.cat([t.Ys, lam * t.Ys[I] + (1 - lam) * t.Ys[J]])
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        Fm = torch.cat([Fs, lam[:, :, None] * Fs[I] + (1 - lam[:, :, None]) * Fs[J]])
        G, N = len(GRID16), len(xm)
        m = sslr.SSLR(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
        lamC = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in GRID16])
        lamU = torch.tensor([1.0 / (2.0 * Cu * n) for _, Cu, _ in GRID16])
        target = torch.tensor([T for _, _, T in GRID16])
        opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=1500, tolerance_grad=1e-9,
                                tolerance_change=1e-13, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            ce = -(torch.log_softmax(m(xm, Fm), -1) * Ym[None]).sum(-1).mean(1)
            loss = (ce + lamC * m.penalty() + lamU * m.level_penalty(target)).sum()
            loss.backward()
            return loss
        opt.step(closure)
        cand += score_model(t, m, Fv, Ft, GRID16, f" a={a:g} mixup")
    return cand


# ---------------------------------------------------------------- APM / SSE

@idea(114)
def apm(t):
    """Secondary estimation on the chosen reference model: the top-class probability
    recalibrated per (confidence decile × cold/peak argmax agreement) cell, learned on
    validation (Beta-smoothed towards the model's own mean); validation bits by 5-fold
    cross-fitting; chosen against the plain model on validation."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    _, Fv, Ft = t.F(a)
    j = peak_index(t)
    with torch.no_grad():
        Pv, Pt = torch.softmax(m(t.xv, Fv)[gi], -1), torch.softmax(m(t.xt, Ft)[gi], -1)

    def cells(P, F):
        conf = P.max(1).values
        q = torch.clamp((conf * 10).long(), max=9)
        agree = (F[:, :, 2].argmax(1) == F[:, :, j].argmax(1)).long()
        return q * 2 + agree

    cv, ct = cells(Pv, Fv), cells(Pt, Ft)

    def fit(idx):
        hit = torch.zeros(20); conf = torch.zeros(20); cnt = torch.zeros(20)
        top = Pv.argmax(1)
        hit.index_add_(0, cv[idx], (top[idx] == t.yv[idx]).double())
        conf.index_add_(0, cv[idx], Pv.max(1).values[idx])
        cnt.index_add_(0, cv[idx], torch.ones(len(idx), dtype=torch.float64))
        return (hit + 4 * conf / cnt.clamp_min(1)) / (cnt + 4)      # 4 pseudo-counts at the model's mean

    def apply(P, c, table):
        top = P.argmax(1)
        pt_new = table[c].clamp(1e-4, 1 - 1e-4)
        pt_old = P.max(1).values
        rest = (1 - pt_new) / (1 - pt_old).clamp_min(1e-12)
        Q = P * rest[:, None]
        Q[torch.arange(len(P)), top] = pt_new
        return Q

    nl = lambda Q, y: float(-torch.log2(Q.gather(1, y[:, None]).clamp_min(1e-12)).mean())
    folds = np.arange(len(t.yv)) % 5
    Qv = torch.zeros_like(Pv)
    for f in range(5):
        tr = torch.tensor(np.where(folds != f)[0]); te = torch.tensor(np.where(folds == f)[0])
        Qv[te] = apply(Pv[te], cv[te], fit(tr))
    Qt = apply(Pt, ct, fit(torch.arange(len(t.yv))))
    acc = lambda Q: float((Q.argmax(1) == t.yt).double().mean())
    return [(nl(Pv, t.yv), nl(Pt, t.yt), acc(Pt), cand[g][3]),
            (nl(Qv, t.yv), nl(Qt, t.yt), acc(Qt), cand[g][3] + " +APM")]
