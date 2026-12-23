"""Batch 5 of the improvement ideas: class gains and low-rank weights, kernel shapes,
backoff variants, memory editing, level pruning and parametrizations, post-hoc
calibration and selection rules."""
import pathlib

import numpy as np
import torch

import sslr
from ideas import (BACKOFF, GRID16, LADDER, dist, fit_score, fit_score_x, gated, idea, knn_dist,
                   lr_probs, readings_d, ref_cands, reference, cached_choice, transformed,
                   with_penalty)
from ideas_s4 import (ParamC, cvecs, d1_median, fit_model, grid_model, peak_index, score_model,
                      sum_only)

HERE = pathlib.Path(__file__).parent
NL = lambda p: -np.log2(np.clip(p, 1e-12, 1))


def plain(t):
    return lambda G, Fs: sslr.SSLR(G, t.xs.shape[1], t.K, Fs.shape[2], coef="shared")


def prior_of(t):
    return (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)


def kernel_readings(t, wfun, a, taus=LADDER, Ys=None, D3=None):
    """Readings with kernel weights wfun(D, τ), backoff a to π, for (s [loo], v, t)."""
    Ys = t.Ys if Ys is None else Ys
    prior = prior_of(t)
    D3 = D3 or (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))

    def R(D, loo):
        out = []
        pr = sslr.loo_prior(Ys) if loo else prior
        for tau in taus:
            w = wfun(D, tau)
            if loo:
                w = w - torch.diag(torch.diag(w))
            out.append(torch.log(((w @ Ys + a * pr) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)
    return R(D3[0], True), R(D3[1], False), R(D3[2], False)


def cache(t):
    enc, task = t.name.split("/") if "/" in t.name else ("bge", t.name)
    return np.load(HERE / "results" / "ideas" / "0" / f"{enc}__{task}_s{t.split}.npz")


def chosen_model(t):
    cand, where = reference(t)
    g = int(np.argmin([c[0] for c in cand]))
    return cand, where, g


# ---------------------------------------------------------------- class structure of c

@idea(130)
def class_gain(t):
    """c_k = s_k c: one scalar gain per class on the shared readings term, s pulled to 1."""
    class M(sslr.SSLR):
        def __init__(s, G):
            super().__init__(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
            s.s = torch.nn.Parameter(torch.ones(G, t.K))

        def forward(s, x, F):
            z = s.b[:, None, :] + torch.einsum("nd,gdk->gnk", x, s.W)
            return z + torch.einsum("nkl,gl->gnk", F, s.c) * s.s[:, None, :]

    pen = lambda m, target: m.level_penalty(target) + ((m.s - 1) ** 2).sum(1)
    return grid_model(t, lambda G, Fs: M(G), pen=pen, tag=" class gain")


@idea(129)
def rank2_class_levels(t):
    """c_kl = c_l + u_k v_l: a rank-1 class-specific correction to the shared c (rank 2 in
    total), u and v L2-pulled to 0 under C_c."""
    class M(sslr.SSLR):
        def __init__(s, G):
            super().__init__(G, t.xs.shape[1], t.K, len(LADDER), coef="shared")
            g = torch.Generator(device="cpu").manual_seed(3)
            s.u = torch.nn.Parameter(0.01 * torch.randn(G, t.K, generator=g, device="cpu").to(torch.get_default_device()))
            s.v = torch.nn.Parameter(0.01 * torch.randn(G, len(LADDER), generator=g, device="cpu").to(torch.get_default_device()))

        def forward(s, x, F):
            return super().forward(x, F) + torch.einsum("nkl,gk,gl->gnk", F, s.u, s.v)

    pen = lambda m, target: m.level_penalty(target) + (m.u ** 2).sum(1) + (m.v ** 2).sum(1)
    return grid_model(t, lambda G, Fs: M(G), pen=pen, tag=" rank-2 class×level")


@idea(128)
def full_class_level(t):
    """Unshared class × level weights (coef per class) under the per-class level penalty."""
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} per-class c", coef="per-class")
        cand += c
    return cand


@idea(60)
def class_level_extra(t):
    """Class-specific extra weights on the cold (τ ≈ 0.01) and peak-region (τ ≈ 0.11)
    levels: 2K extra columns, L2-pulled to 0, so one class (e.g. contradiction) may take a
    negative weight where the others take a positive one."""
    K = t.K
    eye = torch.eye(K)

    def ex(X):
        return torch.cat([X] + [X[:, :, [j]] * eye[None] for j in (2, 9)], 2)
    cand = []
    for a in BACKOFF:
        c, _ = fit_score_x(t, *(ex(X) for X in t.F(a)), len(LADDER), GRID16, f" a={a:g} class×level extra")
        cand += c
    return cand


# ---------------------------------------------------------------- ladders and kernel shapes

@idea(5)
def loo_tau(t):
    """Three levels τ*·{½, 1, 2} with τ* chosen by the leave-one-out likelihood of a single
    kernel estimate on the 750 stored points (instead of the fixed 0.17·d₁ rule)."""
    Ds = dist(t.xs, t.xs)
    Ds.fill_diagonal_(float("inf"))
    prior = prior_of(t)
    best = None
    for tau in np.exp(np.linspace(np.log(0.003), np.log(1.5), 40)):
        w = torch.exp(-Ds / tau)
        p = (w @ t.Ys + 0.003 * prior) / (w.sum(1, keepdim=True) + 0.003)
        b = float(-torch.log2(p.gather(1, t.ys[:, None]).clamp_min(1e-12)).mean())
        if best is None or b < best[0]:
            best = (b, tau)
    taus = best[1] * np.array([0.5, 1.0, 2.0])
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a, taus), GRID16, f" a={a:g} τ*={best[1]:.3g}", coef="shared")
        cand += c
    return cand


@idea(86)
def laplacian_kernel(t):
    """Readings with the kernel exp(−√(d/τ)) (Laplacian in Euclidean distance; the reference
    exp(−d/τ) is Gaussian in it), same ladder."""
    w = lambda D, tau: torch.exp(-torch.sqrt(D / tau))
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a), tag=" Laplacian")


@idea(860)
def cauchy_kernel(t):
    """Readings with the Cauchy kernel 1/(1 + d/τ) (heavy-tailed), same ladder."""
    w = lambda D, tau: 1.0 / (1.0 + D / tau)
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a), tag=" Cauchy")


@idea(87)
def rank_kernel(t):
    """Readings with weights by neighbour rank, w = exp(−r/ρ), r = 0 for the nearest, ρ on a
    16-step ladder 0.25·2^(j/2) (0.25 … 45)."""
    def ranks(D, loo):
        D = D.clone()
        if loo:
            D.fill_diagonal_(float("inf"))
        r = torch.empty_like(D)
        r.scatter_(1, D.argsort(1), torch.arange(D.shape[1], dtype=D.dtype).expand_as(D).contiguous())
        if loo:
            r.fill_diagonal_(float("inf"))
        return r
    R3 = (ranks(dist(t.xs, t.xs), True), ranks(dist(t.xv, t.xs), False), ranks(dist(t.xt, t.xs), False))
    rhos = 0.25 * 2.0 ** (np.arange(16) / 2)
    w = lambda r, rho: torch.exp(-r / rho)
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a, taus=rhos, D3=R3), tag=" rank kernel")


@idea(90)
def top_k_truncation(t):
    """Readings from the 64 nearest stored neighbours only (others get zero weight)."""
    def trunc(D, loo):
        D = D.clone()
        if loo:
            D.fill_diagonal_(float("inf"))
        kth = torch.topk(D, min(64, D.shape[1] - loo), 1, largest=False).values[:, -1:]
        return torch.where(D <= kth, D, torch.full_like(D, float("inf")))
    D3 = (trunc(dist(t.xs, t.xs), True), trunc(dist(t.xv, t.xs), False), trunc(dist(t.xt, t.xs), False))
    w = lambda D, tau: torch.exp(-D / tau)
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a, D3=D3), tag=" top-64")


@idea(96)
def cluster_residual(t):
    """Readings on embeddings minus their projection on their nearest of 8 k-means centres
    of the stored set (the shared template of the cluster), renormalized."""
    from sklearn.cluster import KMeans
    km = KMeans(8, n_init=4, random_state=0).fit(t.xs.cpu().numpy())
    M = torch.tensor(km.cluster_centers_)
    M = M / M.norm(dim=1, keepdim=True)

    def f(x, t):
        c = M[(x @ M.T).argmax(1)]
        return x - (x * c).sum(1, keepdim=True) * c
    return transformed(t, f)


# ---------------------------------------------------------------- backoff

@idea(101)
def two_backoff_banks(t):
    """Readings at backoff 0.001 and 0.03 side by side (32 columns, one shared c): each level
    can take its own blend of the two smoothing strengths."""
    def F(a):
        A, B = t.F(0.001), t.F(0.03)
        return tuple(torch.cat([x, y], 2) for x, y in zip(A, B))
    cand = []
    c, _ = fit_score(t, *F(None), GRID16, " a=0.001+0.03", coef="shared")
    return cand + c


@idea(102)
def backoff_cold(t):
    """Backoff a_j = a·max(1, τ_peak/τ_j): stronger smoothing at the levels colder than the
    0.17·d₁ level."""
    tp = LADDER[peak_index(t)]
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    prior = prior_of(t)

    def F(a):
        def R(D, loo):
            out = []
            for tau in LADDER:
                aj = a * max(1.0, tp / tau)
                w = torch.exp(-D / tau)
                if loo:
                    w = w - torch.diag(torch.diag(w))
                out.append(torch.log(((w @ t.Ys + aj * prior) / (w.sum(1, keepdim=True) + aj)).clamp_min(1e-12)))
            return torch.stack(out, 2)
        return R(D3[0], True), R(D3[1], False), R(D3[2], False)
    return grid_model(t, plain(t), F=F, tag=" backoff∝cold")


@idea(112)
def backoff_chain(t):
    """Recursive backoff: each level backs off (weight a) to the next hotter level's estimate,
    the hottest to π."""
    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))
    prior = prior_of(t)

    def F(a):
        def R(D, loo):
            out, nxt = [], prior.expand(len(D), -1)
            for tau in LADDER[::-1]:
                w = torch.exp(-D / tau)
                if loo:
                    w = w - torch.diag(torch.diag(w))
                nxt = (w @ t.Ys + a * nxt) / (w.sum(1, keepdim=True) + a)
                out.append(torch.log(nxt.clamp_min(1e-12)))
            return torch.stack(out[::-1], 2)
        return R(D3[0], True), R(D3[1], False), R(D3[2], False)
    return grid_model(t, plain(t), F=F, tag=" backoff chain")


@idea(107)
def soft_stored_labels(t):
    """The stored labels in the readings replaced by ½ one-hot + ½ out-of-fold LR probability."""
    ps, _, _ = lr_probs(t)
    Ysoft = 0.5 * t.Ys + 0.5 * ps
    w = lambda D, tau: torch.exp(-D / tau)
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a, Ys=Ysoft), tag=" soft labels")


# ---------------------------------------------------------------- memory

@idea(221)
def prototypes(t):
    """Readings over 16 k-means prototypes per class (fewer when a class is small), each
    weighted by its member count; a stored point is left out of its own prototype."""
    from sklearn.cluster import KMeans
    X = t.xs.cpu().numpy()
    cents, cnts, labs, assign = [], [], [], np.zeros(len(X), int)
    for k in range(t.K):
        idx = np.where(t.ys.cpu().numpy() == k)[0]
        if not len(idx):
            continue
        m = min(16, len(idx))
        km = KMeans(m, n_init=2, random_state=0).fit(X[idx])
        for j in range(m):
            mem = idx[km.labels_ == j]
            assign[mem] = len(cents)
            cents.append(X[mem].sum(0)); cnts.append(len(mem)); labs.append(k)
    S = torch.tensor(np.array(cents)); n = torch.tensor(cnts, dtype=torch.float64)
    Yp = torch.nn.functional.one_hot(torch.tensor(labs), t.K).double()
    unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    P = unit(S / n[:, None])
    asg = torch.tensor(assign)
    prior = prior_of(t)

    def R(x, a, loo):
        D = dist(x, P)
        cnt = n.expand(len(x), -1).clone()
        if loo:                       # own prototype without the point itself
            own = unit(S[asg] - x)
            D[torch.arange(len(x)), asg] = (2 - 2 * (x * own).sum(1)).clamp_min(0)
            cnt[torch.arange(len(x)), asg] -= 1
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau) * cnt
            out.append(torch.log(((w @ Yp + a * prior) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)
    return grid_model(t, plain(t), F=lambda a: (R(t.xs, a, True), R(t.xv, a, False), R(t.xt, a, False)),
                      tag=f" {len(P)} prototypes")


@idea(223)
def edited_memory(t):
    """Wilson editing: stored examples whose 5 nearest stored neighbours mostly disagree with
    their label are dropped from the memory (LR still sees all)."""
    Ds = dist(t.xs, t.xs)
    Ds.fill_diagonal_(float("inf"))
    nb = torch.topk(Ds, 5, 1, largest=False).indices
    keep = ((t.ys[nb] == t.ys[:, None]).sum(1) >= 3).double()
    w = lambda D, tau: torch.exp(-D / tau) * keep[None]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a),
                      tag=f" edited ({int(len(keep) - keep.sum())} dropped)")


# ---------------------------------------------------------------- level pruning and parametrizations

@idea(10)
def prune_levels(t):
    """Levels the chosen reference model uses (|c_j| > 0.02) kept, the rest dropped; the grid
    refitted on those levels."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    used = np.where(np.abs(m.c[gi].detach().cpu().numpy()) > 0.02)[0]
    out = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a, LADDER[used]), GRID16, f" a={a:g} {len(used)} levels", coef="shared")
        out += c
    return out


@idea(11)
def explicit_anchors(t):
    """The coldest and hottest levels replaced by their limits: the 1-NN label (smoothed with
    5 % of π) and log π."""
    prior = prior_of(t)

    def nn_col(D, loo):
        D = D.clone()
        if loo:
            D.fill_diagonal_(float("inf"))
        y = t.Ys[D.argmin(1)]
        return torch.log(0.95 * y + 0.05 * prior)

    D3 = (dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs))

    def F(a):
        out = []
        for X, D, loo in zip(t.F(a), D3, (True, False, False)):
            X = X.clone()
            X[:, :, 0] = nn_col(D, loo)
            X[:, :, -1] = torch.log(prior)[None]
            out.append(X)
        return tuple(out)
    return grid_model(t, plain(t), F=F, tag=" anchors")


@idea(24)
def zero_shot_c(t):
    """c fixed in advance: the other tasks' peak-aligned mean profile, shifted to this task's
    0.17·d₁ level and normalized to Σc = 1; only W and b fitted (C × backoff grid)."""
    C = cvecs(t.name)
    acc, cnt = np.zeros(31), np.zeros(31)
    for c in C:
        p = int(np.argmax(c))
        acc[15 - p:31 - p] += c
        cnt[15 - p:31 - p] += 1
    shape = acc / np.maximum(cnt, 1)
    p0 = peak_index(t)
    c = shape[15 - p0:31 - p0]
    c = c / c.sum()
    grid = [(C_, None, 0.0) for C_ in sslr.CS_READ_LOW]
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        m = sslr.fit(t.xs, t.ys, Fs, grid, False, t.K, fixed=list(c))
        vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
        cand += [(vb, tb, acc, f"C={C_:g} a={a:g} zero-shot c") for (C_, _, _), (vb, _), (tb, acc) in zip(grid, vs, ts)]
    return cand


@idea(26)
def exact_sum(t):
    """Σc = 1 exactly: c = 1/L + (I − 11ᵀ/L) c̃; only the size target penalizes."""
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
        return (torch.sqrt(m.c ** 2 + 1e-6).sum(-1) - target) ** 2
    return grid_model(t, make, pen=pen, tag=" exact Σc=1")


@idea(32)
def smooth_c(t):
    """The reference penalty plus 0.3·Σ(c_{j+1} − 2c_j + c_{j−1})² (smoothness along the ladder)."""
    old = sslr.SSLR.level_penalty

    def pen(self, target):
        c = self.c
        return old(self, target) + 0.3 * ((c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) ** 2).sum(-1)
    return with_penalty(t, pen, " smooth")


@idea(33)
def split_pos_neg(t):
    """c = e^p − e^q (centre and surround non-negative parts) with R(Σc − 1)² + κΣc⁺ + 3κΣc⁻,
    κ = 0.03 (T = 1.25 slot) or 0.3."""
    L = len(LADDER)

    def make(G, Fs):
        class M(ParamC):
            def __init__(s):
                super().__init__(G, t.xs.shape[1], t.K, L)
                s.p = torch.nn.Parameter(torch.full((G, L), float(np.log(1.0 / L))))
                s.q = torch.nn.Parameter(torch.full((G, L), -8.0))

            def c_of(s):
                return torch.exp(s.p) - torch.exp(s.q)
        return M()

    def pen(m, target):
        k = torch.where(target > 1.3, 0.3, 0.03)
        return (sslr.SUM_RATIO * (m.c.sum(-1) - 1) ** 2 + k * torch.exp(m.p).sum(-1)
                + 3 * k * torch.exp(m.q).sum(-1))
    return grid_model(t, make, pen=pen, tag=" c⁺−c⁻")


@idea(35)
def whitened_levels(t):
    """c = M β with M = V Λ^(-1/2) from the stored readings' level covariance (decorrelated
    basis); same penalty on c. Changes only the optimizer's path (the objective is the same)."""
    L = len(LADDER)

    def F(a):
        return t.F(a)

    def make(G, Fs):
        X = Fs.reshape(-1, L)
        X = X - X.mean(0)
        lam, V = torch.linalg.eigh(X.T @ X / len(X))
        M = V / torch.sqrt(lam.clamp_min(1e-8 * lam.max()))
        Minv = torch.linalg.pinv(M)

        class Mod(ParamC):
            def __init__(s):
                super().__init__(G, t.xs.shape[1], t.K, L)
                s.beta = torch.nn.Parameter((torch.full((L,), 1.0 / L) @ Minv.T).expand(G, -1).clone())

            def c_of(s):
                return s.beta @ M.T
        return Mod()
    return grid_model(t, make, F=F, tag=" whitened basis")


@idea(36)
def greedy_levels(t):
    """Forward selection of 1, 2, 3 levels at the reference's chosen setting (16 candidate
    masks fitted batched per step, chosen on validation); candidates from every step."""
    a, gi = cached_choice(t)
    setting = GRID16[gi]
    Fs, Fv, Ft = t.F(a)
    L = len(LADDER)
    sel, out = [], []
    for step in range(3):
        cands = [j for j in range(L) if j not in sel]
        mask = torch.zeros(len(cands), L)
        for r, j in enumerate(cands):
            mask[r, sel + [j]] = 1.0

        class M(sslr.SSLR):
            def forward(s, x, F):
                z = s.b[:, None, :] + torch.einsum("nd,gdk->gnk", x, s.W)
                return z + torch.einsum("nkl,gl->gnk", F, s.c * mask)
        grid = [setting] * len(cands)
        m = fit_model(t, M(len(cands), t.xs.shape[1], t.K, L, coef="shared"), Fs, grid,
                      pen=lambda m, target: sslr.SSLR.level_penalty(type("o", (), {"c": m.c * mask, "shared": True, "fixed": False})(), target))
        res = score_model(t, m, Fv, Ft, grid, "")
        best = int(np.argmin([r[0] for r in res]))
        sel.append(cands[best])
        out.append((res[best][0], res[best][1], res[best][2],
                    f"a={a:g} {setting} levels {sorted(sel)}"))
    return out


# ---------------------------------------------------------------- post-hoc and selection rules

@idea(293)
def temperature_scaling(t):
    """The chosen reference model's logits divided by a temperature s ∈ [0.5, 2] chosen on
    validation (post-hoc calibration; s = 1 is the reference)."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    _, Fv, Ft = t.F(a)
    with torch.no_grad():
        zv, zt = m(t.xv, Fv)[gi], m(t.xt, Ft)[gi]
    out = []
    for s in np.exp(np.linspace(np.log(0.5), np.log(2), 29)):
        bv = float(sslr.bits((zv / s)[None], t.yv, False).mean())
        tb = float(sslr.bits((zt / s)[None], t.yt, False).mean())
        out.append((bv, tb, float((zt.argmax(1) == t.yt).double().mean()), cand[g][3] + f" s={s:.2f}"))
    return out


@idea(64)
def shrunk_strength(t):
    """62's validation-chosen readings strength λ̂, shrunk towards 0 by g²/(g² + se²), where g
    is the validation gain of λ̂ over λ = 0 and se its standard error over validation examples."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    _, Fv, Ft = t.F(a)
    with torch.no_grad():
        def parts(x, F):
            z = m(x, F)[gi]
            r = torch.einsum("nkl,l->nk", F, m.c[gi])
            return z - r, r
        lv, rv = parts(t.xv, Fv)
        lt, rt = parts(t.xt, Ft)
        ex = lambda z, y: sslr.bits(z[None], y, False)[0]
        lams = np.arange(0, 1.501, 0.05)
        vb = [float(ex(lv + l * rv, t.yv).mean()) for l in lams]
        lh = lams[int(np.argmin(vb))]
        d = ex(lv, t.yv) - ex(lv + lh * rv, t.yv)
        gm, se = float(d.mean()), float(d.std() / np.sqrt(len(d)))
        lam = lh * gm ** 2 / (gm ** 2 + se ** 2) if gm > 0 else 0.0
        zt = lt + lam * rt
        return [(0.0, float(ex(zt, t.yt).mean()), float((zt.argmax(1) == t.yt).double().mean()),
                 cand[g][3] + f" λ̂={lh:.2f} → {lam:.2f}")]


@idea(63)
def nn_gap_gate(t):
    """Gate on the 1-NN/LR accuracy gap measured on validation: if 1-NN validation accuracy is
    more than 0.1 below LR's, use the validation-best LR; else the reference (cache based)."""
    c = cache(t)
    D = dist(t.xv, t.xs)
    acc_nn = float((t.ys[D.argmin(1)] == t.yv).double().mean())
    lv, lt = NL(c["lr_v"]).mean(1), NL(c["lr_t"]).mean(1)
    gl = int(np.argmin(lv))
    ps, pv, pt = lr_probs(t)
    acc_lr = float((pv.argmax(1) == t.yv).double().mean())
    rv, rt = NL(c["ref_v"]).mean(1), NL(c["ref_t"]).mean(1)
    gr = int(np.argmin(rv))
    if acc_nn < acc_lr - 0.1:
        return [(float(lv[gl]), float(lt[gl]), None, f"LR (1-NN {acc_nn:.2f} vs LR {acc_lr:.2f})")]
    return [(float(rv[gr]), float(rt[gr]), None, f"{c['ref_tag'][gr]} (1-NN {acc_nn:.2f} vs LR {acc_lr:.2f})")]


@idea(154)
def loo_backoff(t):
    """Backoff chosen by the leave-one-out likelihood of the peak-level reading on the stored
    points (750 examples) instead of on validation; the rest chosen on validation as before."""
    j = peak_index(t)
    best = min(BACKOFF, key=lambda a: float(-(t.F(a)[0][:, :, j].gather(1, t.ys[:, None])).mean()))
    c = ref_cands(t)
    return [x for x in c if f"a={best:g}" in x[3]]


@idea(186)
def disagreement_gate(t):
    """Level weights that move with the label disagreement among the query's 5 nearest stored
    neighbours (1 − the top class share); flags opposite-label close pairs."""
    def feat(D, loo):
        D = D.clone()
        if loo:
            D.fill_diagonal_(float("inf"))
        nb = torch.topk(D, 5, 1, largest=False).indices
        return (1 - t.Ys[nb].mean(1).max(1).values)[:, None]
    gs, gv, gt = feat(dist(t.xs, t.xs), True), feat(dist(t.xv, t.xs), False), feat(dist(t.xt, t.xs), False)
    mu, sd = gs.mean(0), gs.std(0) + 1e-9
    g3 = ((gs - mu) / sd, (gv - mu) / sd, (gt - mu) / sd)
    cand = []
    for a in BACKOFF:
        c, _ = fit_score_x(t, *(gated(F, g) for F, g in zip(t.F(a), g3)), len(LADDER), GRID16,
                           f" a={a:g} disagreement gate")
        cand += c
    return cand


@idea(123)
def random_search(t):
    """Joint random search instead of the grid: 48 settings per backoff, log-uniform
    C ∈ [0.03, 1000], C_c ∈ [0.03, 1], T ∈ [1.1, 2], at backoff ∈ {0.001, 0.003}."""
    rng = np.random.default_rng(11)
    lu = lambda lo, hi, n: np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    grid = list(zip(lu(0.03, 1000, 48), lu(0.03, 1, 48), rng.uniform(1.1, 2.0, 48)))
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a), grid, f" a={a:g} random", coef="shared")
        cand += c
    return cand
