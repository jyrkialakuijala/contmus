"""One improvement idea (research/improvements.md) on one MTEB task split.

The reference is the current best model, "LR + 16 levels, shared c" of
`sslr.py --low-c` (C down to 0.03, backoff a ∈ {0.001, 0.003}, C_c ∈ CU,
T ∈ {1.25, 1.5}, everything chosen on the validation quarter). Each idea is a
function that returns candidates (validation bits, test bits, accuracy, tag);
the validation-best one is reported. Idea 0 refits the reference itself, to
check that this harness reproduces the low-C dumps.

    python3 ideas.py 132 EmotionClassification.v2 --split 0 --dump out.json
    python3 ideas.py 0 minilm/EmotionClassification.v2 --dump out.json
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

import sslr

LADDER = sslr.LADDER
BACKOFF = (0.001, 0.003)                      # as in the low-C sweep
GRID16 = [(C, Cu, T) for C in sslr.CS_READ_LOW for Cu in sslr.CU for T in (1.25, 1.5)]


class Task:
    """A task split as torch tensors, with the reference readings cached per backoff."""

    def __init__(self, name, split):
        xs, ys, xv, yv, xt, yt, _ = next(sslr.splits(argparse.Namespace(
            data="mteb", name=name, split=split, runs=1)))
        T = lambda v, dt=torch.float64: torch.tensor(v, dtype=dt)
        self.name, self.split = name, split
        self.xs, self.xv, self.xt = T(xs), T(xv), T(xt)
        self.K = int(max(ys.max(), yv.max(), yt.max())) + 1
        self.ys, self.yv, self.yt = T(ys, torch.long), T(yv, torch.long), T(yt, torch.long)
        self.Ys = torch.nn.functional.one_hot(self.ys, self.K).double()
        self._F = {}

    def F(self, a, taus=LADDER):
        """(Fs, Fv, Ft): readings of the stored set (leave-one-out), validation and test."""
        key = (a, tuple(np.round(taus, 12)))
        if key not in self._F:
            R = lambda xq, loo=False: sslr.readings(xq, self.xs, self.Ys, taus, a, False, self_loo=loo)
            self._F[key] = (R(self.xs, True), R(self.xv), R(self.xt))
        return self._F[key]


def fit_score(t, Fs, Fv, Ft, grid, tag="", **kw):
    """Fit the grid on (xs, Fs); candidates scored on validation and test."""
    m = sslr.fit(t.xs, t.ys, Fs, grid, False, t.K, **kw)
    vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
    out = []
    for g, ((C, Cu, T), (vb, _), (tb, acc)) in enumerate(zip(grid, vs, ts)):
        out.append((vb, tb, acc, f"C={C:g}" + (f" Cc={Cu:g} T={T:g}" if Cu else "") + tag))
    return out, m


def reference(t):
    """The low-C reference: candidates over backoff × GRID16, plus where the best one is."""
    cand, where = [], []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        c, m = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g}", coef="shared")
        cand += c
        where += [(a, g, m) for g in range(len(GRID16))]
    return cand, where


def chosen(t):
    """The reference's validation choice, read from its low-C dump: (a, (C, C_c, T), test bits)."""
    enc, task = t.name.split("/") if "/" in t.name else ("bge", t.name)
    d = json.load(open(f"results/sslr/mteb_lowc/{enc}/{task}_s{t.split}.json"))
    tb, _, tag = d["res"]["LR + 16 levels, shared c"][0]
    kv = dict(p.split("=") for p in tag.split() if "=" in p and not p.startswith("Σ"))
    return float(kv["a"]), (float(kv["C"]), float(kv["Cc"]), float(kv["T"])), tb


def fit_chosen(t, xs, ys, a, setting):
    """Refit the chosen setting on (xs, ys), which are also the memory."""
    Y = torch.nn.functional.one_hot(ys, t.K).double()
    F = sslr.readings(xs, xs, Y, LADDER, a, False, self_loo=True)
    return sslr.fit(xs, ys, F, [setting], False, t.K, coef="shared"), Y


class SSLRX(sslr.SSLR):
    """Shared-c SSLR whose readings F carry L level columns and then Lx extra columns
    (for example level × local-feature products) with their own weights v, pulled
    towards 0 by ‖v‖²/(2 C_c n) instead of the level penalty."""

    def __init__(self, G, dim, K, L, Lx):
        super().__init__(G, dim, K, L, coef="shared")
        self.Lx = Lx
        self.v = torch.nn.Parameter(torch.zeros(G, Lx))

    def forward(self, x, F):
        z = super().forward(x, F[:, :, :self.L])
        return z + torch.einsum("nkl,gl->gnk", F[:, :, self.L:], self.v)


def fit_x(t, Fs, L, grid):
    """sslr.fit for SSLRX: F has L level columns, then extra columns."""
    G, n = len(grid), len(t.xs)
    m = SSLRX(G, t.xs.shape[1], t.K, L, Fs.shape[2] - L)
    lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in grid])
    lam_u = torch.tensor([1.0 / (2.0 * Cu * n) for _, Cu, _ in grid])
    target = torch.tensor([T for _, _, T in grid])
    opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=1500, tolerance_grad=1e-9,
                            tolerance_change=1e-13, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (sslr.bits(m(t.xs, Fs), t.ys, False).mean(1) * sslr.LN2 + lam * m.penalty()
                + lam_u * (m.level_penalty(target) + (m.v ** 2).sum(1))).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return m


def fit_score_x(t, Fs, Fv, Ft, L, grid, tag=""):
    m = fit_x(t, Fs, L, grid)
    vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
    return [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g}" + tag)
            for (C, Cu, T), (vb, _), (tb, acc) in zip(grid, vs, ts)], m


def knn_dist(xq, xs, ks, loo=False):
    """(nq, len(ks)) distance d = 2 − 2cos to the k-th nearest stored point."""
    d = (2.0 - 2.0 * xq @ xs.T).clamp_min(0.0)
    if loo:
        d = d + torch.diag(torch.full((len(xs),), float("inf")))
    s = torch.sort(d, 1).values
    return torch.stack([s[:, k - 1] for k in ks], 1)


def local_features(t, ks=(1, 10)):
    """Standardized log k-NN distances for stored (leave-one-out), validation and test queries."""
    gs = torch.log(knn_dist(t.xs, t.xs, ks, loo=True) + 1e-6)
    mu, sd = gs.mean(0), gs.std(0) + 1e-9
    f = lambda x: (torch.log(knn_dist(x, t.xs, ks) + 1e-6) - mu) / sd
    return (gs - mu) / sd, f(t.xv), f(t.xt)


def gated(F, g):
    """Readings followed by level × feature products: (n, K, L + L·nf)."""
    n, K, L = F.shape
    return torch.cat([F, (F[:, :, :, None] * g[:, None, None, :]).reshape(n, K, -1)], 2)


def readings_d(Dq, Ys, taus, a, loo=False):
    """sslr.readings from a given (nq, ns) distance matrix."""
    prior = (Ys.sum(0) + 0.5) / (len(Ys) + 0.5 * Ys.shape[1])
    out = []
    for tau in taus:
        w = torch.exp(-Dq / tau)
        if loo:
            w.fill_diagonal_(0.0)
        p = (w @ Ys + a * prior) / (w.sum(1, keepdim=True) + a)
        out.append(torch.log(p.clamp_min(1e-12)))
    return torch.stack(out, 2)


def dist(xq, xs):
    return (2.0 - 2.0 * xq @ xs.T).clamp_min(0.0)


def scaled_grid(t, scale):
    """Reference grid on readings of rescaled distances; scale(t) gives (Ds, Dv, Dt)."""
    Ds, Dv, Dt = scale(t)
    cand = []
    for a in BACKOFF:
        F = [readings_d(Ds, t.Ys, LADDER, a, loo=True), readings_d(Dv, t.Ys, LADDER, a),
             readings_d(Dt, t.Ys, LADDER, a)]
        c, _ = fit_score(t, *F, GRID16, f" a={a:g}", coef="shared")
        cand += c
    return cand


def knn_scale(t, k):
    """s(x) = d_k(x) / median over stored points of d_k (leave-one-out)."""
    ss = knn_dist(t.xs, t.xs, (k,), loo=True)[:, 0]
    med = ss.median().clamp_min(1e-3)
    # floor at 1/10 of the median: exact duplicates (d_k = 0) would otherwise divide by zero
    f = lambda s: (s / med).clamp_min(0.1)
    return (f(ss), f(knn_dist(t.xv, t.xs, (k,))[:, 0]), f(knn_dist(t.xt, t.xs, (k,))[:, 0]))


def transformed(t, f):
    """Reference grid with readings on transformed embeddings f(x) (renormalized); LR unchanged."""
    zs, zv, zt = f(t.xs, t), f(t.xv, t), f(t.xt, t)
    n = lambda z: z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
    zs, zv, zt = n(zs), n(zv), n(zt)
    return scaled_grid(t, lambda t: (dist(zs, zs), dist(zv, zs), dist(zt, zs)))


def ref_cands(t):
    """The reference candidates (validation bits, test bits, None, tag) from idea 0's cache
    when it is there, else refitted."""
    enc, task = t.name.split("/") if "/" in t.name else ("bge", t.name)
    f = pathlib.Path(f"results/ideas/0/{enc}__{task}_s{t.split}.npz")
    if f.exists():
        c = np.load(f)
        nl = lambda p: -np.log2(np.clip(p, 1e-12, 1)).mean(1)
        return [(v, te, None, str(tag) + " [reference]") for v, te, tag in
                zip(nl(c["ref_v"]), nl(c["ref_t"]), c["ref_tag"])]
    return [(v, te, acc, tag + " [reference]") for v, te, acc, tag in reference(t)[0]]


IDEAS = {}


def idea(i):
    def reg(f):
        IDEAS[i] = f
        return f
    return reg


CACHE = {}          # idea 0 puts per-candidate arrays here; main() saves them as .npz


@torch.no_grad()
def p_true(m, x, F, y):
    """(G, n) probability each model gives the true label."""
    return torch.softmax(m(x, F), -1).gather(-1, y.expand(m.b.shape[0], -1)[..., None])[..., 0]


@idea(0)
def reproduce(t):
    """The reference itself (checks the harness against the low-C dumps), and a cache for
    the ideas that only combine or select fitted models: for every candidate of LR (fine C
    grid) and of the 16-level reference, p(true label) on validation and test."""
    m = sslr.fit(t.xs, t.ys, None, [(C, None, 0.0) for C in sslr.CS_FINE], False, t.K)
    CACHE["lr_v"], CACHE["lr_t"] = p_true(m, t.xv, None, t.yv), p_true(m, t.xt, None, t.yt)
    CACHE["lr_C"] = torch.tensor(sslr.CS_FINE)
    cand, pv, pt, tags = [], [], [], []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        c, m = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g}", coef="shared")
        cand += c
        pv.append(p_true(m, t.xv, Fv, t.yv)); pt.append(p_true(m, t.xt, Ft, t.yt))
    CACHE["ref_v"], CACHE["ref_t"] = torch.cat(pv), torch.cat(pt)
    CACHE["ref_tag"] = np.array([c[3] for c in cand])
    return cand


def other_encoder(t):
    """The same split's stored, validation and test embeddings from the other encoder."""
    other = t.name.split("/", 1)[1] if "/" in t.name else "minilm/" + t.name
    xs, ys, xv, yv, xt, yt, _ = next(sslr.splits(argparse.Namespace(
        data="mteb", name=other, split=t.split, runs=1)))
    assert (ys == t.ys.cpu().numpy()).all() and (yt == t.yt.cpu().numpy()).all()
    return [torch.tensor(v, dtype=torch.float64) for v in (xs, xv, xt)]


@idea(93)
def two_encoders(t):
    """The reference plus a second bank of 16 readings computed on the other encoder's
    embeddings (BGE ↔ MiniLM); one shared c over the 32 levels. The linear part keeps
    the task's own encoder."""
    os_, ov, ot = other_encoder(t)
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        R = lambda xq, loo=False: sslr.readings(xq, os_, t.Ys, LADDER, a, False, self_loo=loo)
        Gs, Gv, Gt = R(os_, True), R(ov), R(ot)
        c, _ = fit_score(t, torch.cat([Fs, Gs], 2), torch.cat([Fv, Gv], 2), torch.cat([Ft, Gt], 2),
                         GRID16, f" a={a:g}", coef="shared")
        cand += c
    return cand


@idea(29)
def query_dependent_c(t):
    """c(x) = c + V g(x): the level weights move with the query's local scale, g = the
    standardized log distances to its 1st and 10th nearest stored neighbours (32 extra
    weights, L2-pulled to 0 with the same C_c)."""
    gs, gv, gt = local_features(t)
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        c, _ = fit_score_x(t, gated(Fs, gs), gated(Fv, gv), gated(Ft, gt), len(LADDER), GRID16,
                           f" a={a:g}")
        cand += c
    return cand


@idea(2)
def per_query_bandwidth(t):
    """Distances divided by s(x) = d₁(x)/median d₁: each query reads at its own scale."""
    def sc(t):
        ss, sv, st = knn_scale(t, 1)
        return dist(t.xs, t.xs) / ss[:, None], dist(t.xv, t.xs) / sv[:, None], dist(t.xt, t.xs) / st[:, None]
    return scaled_grid(t, sc)


@idea(3)
def kth_neighbour_bandwidth(t):
    """As 2 with the 10th neighbour: s(x) = d₁₀(x)/median d₁₀."""
    def sc(t):
        ss, sv, st = knn_scale(t, 10)
        return dist(t.xs, t.xs) / ss[:, None], dist(t.xv, t.xs) / sv[:, None], dist(t.xt, t.xs) / st[:, None]
    return scaled_grid(t, sc)


@idea(4)
def sample_point_bandwidth(t):
    """Distances divided by the stored point's own scale s(x_i) = d₁₀(x_i)/median d₁₀."""
    def sc(t):
        ss, _, _ = knn_scale(t, 10)
        return dist(t.xs, t.xs) / ss[None], dist(t.xv, t.xs) / ss[None], dist(t.xt, t.xs) / ss[None]
    return scaled_grid(t, sc)


@idea(89)
def local_scaling(t):
    """Self-tuning local scaling: d(x, x_i) / √(s(x) s(x_i)), s from the 7th neighbour."""
    def sc(t):
        ss, sv, st = knn_scale(t, 7)
        g = lambda sq: torch.sqrt(sq[:, None] * ss[None])
        return dist(t.xs, t.xs) / g(ss), dist(t.xv, t.xs) / g(sv), dist(t.xt, t.xs) / g(st)
    return scaled_grid(t, sc)


@idea(82)
def all_but_the_top(t):
    """Readings on embeddings with the stored mean and the top D principal directions
    removed (D = dim/100, at least 2), as in "all-but-the-top"."""
    def f(x, t):
        mu = t.xs.mean(0)
        if not hasattr(t, "_pcs"):
            D = max(2, t.xs.shape[1] // 100)
            t._pcs = torch.linalg.svd(t.xs - mu, full_matrices=False).Vh[:D]
        z = x - mu
        return z - (z @ t._pcs.T) @ t._pcs
    return transformed(t, f)


@idea(83)
def centring(t):
    """Readings on embeddings minus the stored mean (renormalized)."""
    return transformed(t, lambda x, t: x - t.xs.mean(0))


def with_sum(t, sum_target=1.0, ratio=sslr.SUM_RATIO, grid=GRID16, tag=""):
    """The reference grid with the level penalty R(Σc − s)² + (Σ|c| − sT)²."""
    old_ratio, old_pen = sslr.SUM_RATIO, sslr.SSLR.level_penalty
    sslr.SUM_RATIO = ratio

    def pen(self, target):
        c = self.c[:, None, :]
        p = sslr.SUM_RATIO * ((c.sum(-1) - sum_target) ** 2).sum(1)
        size = torch.sqrt(c * c + 1e-6).sum(-1)
        return p + ((size - sum_target * target[:, None]) ** 2).sum(1)
    sslr.SSLR.level_penalty = pen
    try:
        cand = []
        for a in BACKOFF:
            c, _ = fit_score(t, *t.F(a), grid, f" a={a:g}" + tag, coef="shared")
            cand += c
    finally:
        sslr.SUM_RATIO, sslr.SSLR.level_penalty = old_ratio, old_pen
    return cand


@idea(54)
def free_sum(t):
    """The reference's candidates plus the same grid with the Σc pull 100× softer (R = 1):
    validation may pick a tempered (Σc < 1) or sharpened (Σc > 1) reading."""
    return ref_cands(t) + with_sum(t, ratio=1.0, tag=" R=1")


@idea(61)
def nest_lr(t):
    """The reference's candidates plus readings shrunk towards LR: Σc → λ and Σ|c| → λT,
    λ ∈ {0.25, 0.5, 0.75}, so validation can move continuously from LR to the reference."""
    out = ref_cands(t)
    for lam in (0.25, 0.5, 0.75):
        out += with_sum(t, sum_target=lam, tag=f" λ={lam:g}")
    return out


def entropy_features(t, F3):
    """Label entropy of the readings at 3 levels (τ ≈ 0.04, 0.16, 0.64) for (s, v, t)."""
    H = lambda F: -(F.exp() * F).sum(1)                # (n, 3)
    hs, hv, ht = (H(F[:, :, [6, 10, 14]]) for F in F3)
    mu, sd = hs.mean(0), hs.std(0) + 1e-9
    return (hs - mu) / sd, (hv - mu) / sd, (ht - mu) / sd


def gated_grid(t, feats):
    """The reference grid with level × feature columns; feats(t, (Fs, Fv, Ft)) → (gs, gv, gt)."""
    cand = []
    for a in BACKOFF:
        F3 = t.F(a)
        gs, gv, gt = (g.clamp(-3, 3) for g in feats(t, F3))   # unclipped 65 hit 58 bits
        c, _ = fit_score_x(t, gated(F3[0], gs), gated(F3[1], gv), gated(F3[2], gt), len(LADDER),
                           GRID16, f" a={a:g}")
        cand += c
    return cand


@idea(187)
def entropy_gate(t):
    """Level weights that move with the local label entropy of the readings at
    τ ≈ 0.04, 0.16, 0.64 (48 extra weights, L2-pulled to 0)."""
    return gated_grid(t, entropy_features)


@idea(65)
def local_gate(t):
    """Level weights that move with local scale and local label entropy: the features
    of 29 and 187 together (80 extra weights)."""
    ls = local_features(t)
    return gated_grid(t, lambda t, F3: tuple(torch.cat([a, b], 1)
                                             for a, b in zip(ls, entropy_features(t, F3))))


@idea(1)
def relative_ladder(t):
    """16 half-octave levels centred on 0.17·d₁ (median leave-one-out nearest-neighbour
    distance) instead of the fixed 0.005 … 0.905."""
    d1 = float(knn_dist(t.xs, t.xs, (1,), loo=True)[:, 0].median())
    taus = 0.17 * d1 * 2.0 ** ((np.arange(16) - 8) / 2.0)
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *t.F(a, taus), GRID16, f" a={a:g} d₁={d1:.3g}", coef="shared")
        cand += c
    return cand


@idea(81)
def nca_metric(t):
    """Readings on a learned projection: NCA (soft leave-one-out neighbour likelihood at
    τ = 0.17·d₁) fitted on the stored set, rank 64, started from the top-64 principal
    directions, with an L2 pull towards that start; LR unchanged."""
    mu = t.xs.mean(0)
    V = torch.linalg.svd(t.xs - mu, full_matrices=False).Vh[:64].T.contiguous().clone()
    d1 = float(knn_dist(t.xs, t.xs, (1,), loo=True)[:, 0].median())
    A0 = V.clone()
    A = torch.nn.Parameter(V)
    opt = torch.optim.LBFGS([A], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
    eye = torch.eye(len(t.xs), dtype=torch.bool)

    def proj(x):
        z = x @ A
        return z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def closure():
        opt.zero_grad()
        z = proj(t.xs)
        logits = (-(2 - 2 * z @ z.T) / (0.17 * d1)).masked_fill(eye, -float("inf"))
        lp = torch.log_softmax(logits, 1)
        same = t.Ys @ t.Ys.T
        loss = -torch.logsumexp(lp.masked_fill(same == 0, -float("inf")), 1).mean() \
            + 1e-2 * ((A - A0) ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        zs, zv, zt = proj(t.xs), proj(t.xv), proj(t.xt)
    return scaled_grid(t, lambda t: (dist(zs, zs), dist(zv, zs), dist(zt, zs)))


@idea(232)
def transductive_memory(t):
    """Stage 1 fits the reference; its predictions on the validation and test queries become
    soft labels for extra memory items (weight 0.5). Stage 2 refits the grid with readings over
    the stored + unlabelled memory (a query never reads itself)."""
    cand, where = reference(t)
    g = int(np.argmin([c[0] for c in cand]))
    a0, gi, m = where[g]
    Fv0, Ft0 = t.F(a0)[1], t.F(a0)[2]
    with torch.no_grad():
        Pv = torch.softmax(m(t.xv, Fv0)[gi], -1)
        Pt = torch.softmax(m(t.xt, Ft0)[gi], -1)
    xm = torch.cat([t.xs, t.xv, t.xt])
    Ym = torch.cat([t.Ys, 0.5 * Pv, 0.5 * Pt])
    ns, nv = len(t.xs), len(t.xv)
    D = dist(xm, xm)
    D.fill_diagonal_(float("inf"))                       # nobody reads itself
    out = []
    for a in BACKOFF:
        prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
        def R(rows):
            res = []
            for tau in LADDER:
                w = torch.exp(-D[rows] / tau)
                p = (w @ Ym + a * prior) / (w @ Ym.sum(1, keepdim=True) + a)
                res.append(torch.log(p.clamp_min(1e-12)))
            return torch.stack(res, 2)
        Fs, Fv, Ft = R(slice(0, ns)), R(slice(ns, ns + nv)), R(slice(ns + nv, None))
        c, _ = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g} transductive", coef="shared")
        out += c
    return out


@idea(124)
def mlp_base(t):
    """The linear part replaced by a one-hidden-layer MLP (64 tanh units, L2 on all its
    weights with the same C) under the same 16 readings and level penalty."""
    class M(sslr.SSLR):
        def __init__(self, G, dim, K, L):
            super().__init__(G, 64, K, L, coef="shared")
            self.U = torch.nn.Parameter(0.05 * torch.randn(G, dim, 64,
                                                           generator=torch.Generator().manual_seed(1),
                                                           device="cpu").to(torch.get_default_device()))
            self.dim = dim

        def forward(self, x, F):
            h = torch.tanh(torch.einsum("nd,gdh->gnh", x, self.U))
            z = self.b[:, None, :] + torch.einsum("gnh,ghk->gnk", h, self.W)
            return z + torch.einsum("nkl,gl->gnk", F, self.c)

        def penalty(self):
            return (self.W ** 2).sum((1, 2)) + (self.U ** 2).sum((1, 2)) + (self.b ** 2).sum(1)

    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        G, n = len(GRID16), len(t.xs)
        m = M(G, t.xs.shape[1], t.K, len(LADDER))
        lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in GRID16])
        lam_u = torch.tensor([1.0 / (2.0 * Cu * n) for _, Cu, _ in GRID16])
        target = torch.tensor([T for _, _, T in GRID16])
        opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=1500, tolerance_grad=1e-9,
                                tolerance_change=1e-13, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (sslr.bits(m(t.xs, Fs), t.ys, False).mean(1) * sslr.LN2 + lam * m.penalty()
                    + lam_u * m.level_penalty(target)).sum()
            loss.backward()
            return loss
        opt.step(closure)
        vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
        cand += [(vb, tb, acc, f"C={C:g} Cc={Cu:g} T={T:g} a={a:g} mlp")
                 for (C, Cu, T), (vb, _), (tb, acc) in zip(GRID16, vs, ts)]
    return cand


def cached_choice(t):
    """(a, grid index) of the validation-best reference candidate, from idea 0's cache."""
    enc, task = t.name.split("/") if "/" in t.name else ("bge", t.name)
    c = np.load(f"results/ideas/0/{enc}__{task}_s{t.split}.npz")
    g = int(np.argmin(-np.log2(np.clip(c["ref_v"], 1e-12, 1)).mean(1)))
    return BACKOFF[g // len(GRID16)], g % len(GRID16)


@idea(1320)
def refit_all_batched(t):
    """132 done like the reference: the whole grid refitted batched on stored + validation
    (1000 examples, all in the memory); the setting chosen on validation (idea 0) is used."""
    a, gi = cached_choice(t)
    xa = torch.cat([t.xs, t.xv]); ya = torch.cat([t.ys, t.yv])
    Ya = torch.nn.functional.one_hot(ya, t.K).double()
    Fa = sslr.readings(xa, xa, Ya, LADDER, a, False, self_loo=True)
    Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)
    m = sslr.fit(xa, ya, Fa, GRID16, False, t.K, coef="shared")
    tb, acc = sslr.score(m, t.xt, Ft, t.yt, False)[gi]
    return [(0.0, tb, acc, f"a={a:g} grid {gi} refit batched on stored+val")]


@idea(1330)
def val_in_memory_batched(t):
    """133 done like the reference: the grid refitted batched on the stored examples, the
    chosen model then reads stored + validation examples at test time."""
    a, gi = cached_choice(t)
    Fs, _, _ = t.F(a)
    m = sslr.fit(t.xs, t.ys, Fs, GRID16, False, t.K, coef="shared")
    xa = torch.cat([t.xs, t.xv]); ya = torch.cat([t.ys, t.yv])
    Ya = torch.nn.functional.one_hot(ya, t.K).double()
    Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)
    tb, acc = sslr.score(m, t.xt, Ft, t.yt, False)[gi]
    return [(0.0, tb, acc, f"a={a:g} grid {gi} +val memory")]


def with_penalty(t, pen, tag="", grid=GRID16, F=None):
    """The reference grid with SSLR.level_penalty replaced by pen(self, target)."""
    old = sslr.SSLR.level_penalty
    sslr.SSLR.level_penalty = pen
    try:
        cand = []
        for a in BACKOFF:
            c, _ = fit_score(t, *(F(a) if F else t.F(a)), grid, f" a={a:g}" + tag, coef="shared")
            cand += c
    finally:
        sslr.SSLR.level_penalty = old
    return cand


@idea(27)
def l1_levels(t):
    """Level penalty R(Σc − 1)² + κΣ|c| (convex) instead of the size target; κ ∈ {0.03, 0.3}
    takes the place of T ∈ {1.25, 1.5}."""
    kappa = {1.25: 0.03, 1.5: 0.3}

    def pen(self, target):
        c = self.c
        k = torch.tensor([kappa[float(x)] for x in target])
        return sslr.SUM_RATIO * (c.sum(-1) - 1) ** 2 + k * torch.sqrt(c * c + 1e-6).sum(-1)
    return with_penalty(t, pen, " L1")


@idea(46)
def no_surround(t):
    """Ablation: the reference with negative level weights forbidden (a stiff pull on c < 0)."""
    old = sslr.SSLR.level_penalty

    def pen(self, target):
        return old(self, target) + 1e4 * (torch.relu(-self.c) ** 2).sum(-1)
    return with_penalty(t, pen, " c≥0")


@idea(39)
def prior_term(t):
    """β log π as one more reading column under the shared c (predicted: no effect, the
    class bias absorbs it). β is the 17th weight of c."""
    logpi = torch.log((t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K))

    def F(a):
        return tuple(torch.cat([X, logpi.expand(len(X), -1)[:, :, None]], 2) for X in t.F(a))
    return with_penalty(t, sslr.SSLR.level_penalty, " +logπ", F=F)


@idea(135)
def early_stopping(t):
    """The reference's candidates plus the same grid fitted with L-BFGS stopped early
    (at most 30 or 100 iterations instead of 1500); validation picks."""
    out = ref_cands(t)
    orig = torch.optim.LBFGS
    for it in (30, 100):
        class Short(orig):
            def __init__(self, params, **kw):
                kw["max_iter"] = it
                super().__init__(params, **kw)
        torch.optim.LBFGS = Short
        try:
            for a in BACKOFF:
                c, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} iter≤{it}", coef="shared")
                out += c
        finally:
            torch.optim.LBFGS = orig
    return out


@idea(42)
def leave_nearest_out(t):
    """16 more readings with each query's nearest stored neighbour left out (32 levels,
    one shared c): lets the fit discount the single closest copy explicitly."""
    def lno(D, loo):
        D = D.clone()
        if loo:
            D.fill_diagonal_(float("inf"))
        D[torch.arange(len(D)), D.argmin(1)] = float("inf")
        return D

    def F(a):
        base = t.F(a)
        Ds, Dv, Dt = lno(dist(t.xs, t.xs), True), lno(dist(t.xv, t.xs), False), lno(dist(t.xt, t.xs), False)
        extra = (readings_d(Ds, t.Ys, LADDER, a), readings_d(Dv, t.Ys, LADDER, a),
                 readings_d(Dt, t.Ys, LADDER, a))
        return tuple(torch.cat([b, e], 2) for b, e in zip(base, extra))
    return with_penalty(t, sslr.SSLR.level_penalty, " +LNO", F=F)


@idea(88)
def hubness(t):
    """CSLS-style hubness correction: d'(x, x_i) = d(x, x_i) + r_i − mean r, where r_i is
    stored point i's mean distance to its 10 nearest stored neighbours, sign-flipped so
    that hubs (small r) are pushed away: d' = d + (mean r − r_i)."""
    r = torch.sort(dist(t.xs, t.xs) + torch.diag(torch.full((len(t.xs),), float("inf"))),
                   1).values[:, :10].mean(1)
    adj = (r.mean() - r)[None]
    return scaled_grid(t, lambda t: ((dist(t.xs, t.xs) + adj).clamp_min(0),
                                     (dist(t.xv, t.xs) + adj).clamp_min(0),
                                     (dist(t.xt, t.xs) + adj).clamp_min(0)))


def lr_probs(t, folds=5):
    """Validation-chosen LR: out-of-fold probabilities for the stored points, and the
    all-stored fit's probabilities for validation and test."""
    grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    m = sslr.fit(t.xs, t.ys, None, grid, False, t.K)
    g = int(np.argmin([v[0] for v in sslr.score(m, t.xv, None, t.yv, False)]))
    with torch.no_grad():
        pv, pt = torch.softmax(m(t.xv, None)[g], -1), torch.softmax(m(t.xt, None)[g], -1)
    ps = torch.zeros(len(t.xs), t.K)
    idx = np.random.default_rng(5).permutation(len(t.xs))
    for f in range(folds):
        te = torch.tensor(np.sort(idx[f::folds])); tr = torch.tensor(np.setdiff1d(idx, idx[f::folds]))
        mf = sslr.fit(t.xs[tr], t.ys[tr], None, [grid[g]], False, t.K)
        with torch.no_grad():
            ps[te] = torch.softmax(mf(t.xs[te], None)[0], -1)
    return ps, pv, pt


@idea(103)
def backoff_to_lr(t):
    """Readings back off to the query's own (out-of-fold for stored points) LR prediction
    instead of the class prior: p = (Σ w y + a p_LR(x)) / (Σ w + a), a ∈ {0.001, 0.003, 0.03}."""
    ps, pv, pt = lr_probs(t)

    def R(D, P, a, loo=False):
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if loo:
                w.fill_diagonal_(0.0)
            out.append(torch.log(((w @ t.Ys + a * P) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)
    cand = []
    for a in BACKOFF + (0.03,):
        F = (R(dist(t.xs, t.xs), ps, a, True), R(dist(t.xv, t.xs), pv, a), R(dist(t.xt, t.xs), pt, a))
        c, _ = fit_score(t, *F, GRID16, f" a={a:g} backoff→LR", coef="shared")
        cand += c
    return cand


@idea(108)
def residual_readings(t):
    """16 extra columns reading the stored points' out-of-fold LR residuals y − p_LR (kernel
    averages, linear not log), with their own L2-pulled weights."""
    ps, _, _ = lr_probs(t)
    Rs = t.Ys - ps

    def res(D, loo=False):
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if loo:
                w.fill_diagonal_(0.0)
            out.append((w @ Rs) / (w.sum(1, keepdim=True) + 1e-3))
        return torch.stack(out, 2)
    E = (res(dist(t.xs, t.xs), True), res(dist(t.xv, t.xs)), res(dist(t.xt, t.xs)))
    cand = []
    for a in BACKOFF:
        F = t.F(a)
        c, _ = fit_score_x(t, *(torch.cat([f, e], 2) for f, e in zip(F, E)), len(LADDER), GRID16,
                           f" a={a:g} +residuals")
        cand += c
    return cand


@idea(117)
def test_prior_em(t):
    """The reference, with the test predictions adapted to the test label prior by EM
    (Saerens et al. 2002); selection on validation as before."""
    cand, where = reference(t)
    g = int(np.argmin([c[0] for c in cand]))
    a, gi, m = where[g]
    with torch.no_grad():
        P = torch.softmax(m(t.xt, t.F(a)[2])[gi], -1)
    pi0 = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    pi = pi0.clone()
    for _ in range(100):
        Q = P * (pi / pi0)
        Q = Q / Q.sum(1, keepdim=True)
        pi = (Q.sum(0) + len(Q) * pi0) / (2 * len(Q))    # MAP: train prior as n_test pseudo-counts
    tb = float(-torch.log2(Q.gather(1, t.yt[:, None]).clamp_min(1e-12)).mean())
    acc = float((Q.argmax(1) == t.yt).double().mean())
    return [(cand[g][0], tb, acc, cand[g][3] + " +EM prior")]


@idea(231)
def class_mean_bank(t):
    """16 more readings over class centroids (leave-one-out centroids for stored points):
    p_k ∝ exp(−d(x, μ_k)/τ), mixed with backoff to π; one shared c over 32 levels."""
    S = t.Ys.T @ t.xs                                      # (K, dim) class sums
    cnt = t.Ys.sum(0)

    def cent_d(x, loo):
        if loo:                                            # remove the point from its own class mean
            mu = (S[None] - t.Ys[:, :, None] * x[:, None, :]) / (cnt[None, :, None] - t.Ys[:, :, None]).clamp_min(1)
        else:
            mu = (S / cnt[:, None].clamp_min(1))[None].expand(len(x), -1, -1)
        mu = mu / mu.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return (2 - 2 * torch.einsum("nd,nkd->nk", x, mu)).clamp_min(0)

    pri = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)

    def R(dc, a):
        return torch.stack([torch.log_softmax(-dc / tau, 1).exp().mul(1 - a).add(a * pri).log()
                            for tau in LADDER], 2)

    def F(a):
        base = t.F(a)
        ex = (R(cent_d(t.xs, True), a), R(cent_d(t.xv, False), a), R(cent_d(t.xt, False), a))
        return tuple(torch.cat([b, e], 2) for b, e in zip(base, ex))
    return with_penalty(t, sslr.SSLR.level_penalty, " +centroids", F=F)


@idea(230)
def pca_readings(t):
    """Readings on the stored-mean-centred embeddings projected on their top 64 principal
    directions (renormalized); LR unchanged."""
    def f(x, t):
        mu = t.xs.mean(0)
        if not hasattr(t, "_pc64"):
            t._pc64 = torch.linalg.svd(t.xs - mu, full_matrices=False).Vh[:64]
        return (x - mu) @ t._pc64.T
    return transformed(t, f)


@idea(28)
def per_class_shrunk(t):
    """Per-class level weights c_k = c + δ_k, the shared c under the reference penalty and
    δ pulled to 0 with ‖δ‖²/(2 C_c n)."""
    K, L = t.K, len(LADDER)

    def F(F3):          # columns: the 16 levels, then 16·K class-masked copies
        def ex(X):
            n = len(X)
            eye = torch.eye(K)
            return (X[:, :, None, :] * eye[None, :, :, None]).reshape(n, K, K * L)
        return tuple(torch.cat([X, ex(X)], 2) for X in F3)
    cand = []
    for a in BACKOFF:
        c, _ = fit_score_x(t, *F(t.F(a)), L, GRID16, f" a={a:g} per-class δ")
        cand += c
    return cand


@idea(141)
def cv_selection(t):
    """Setting chosen by 4-fold cross-validation on the 1000 labelled examples (fold 0 is
    the original stored/validation split) instead of the single validation quarter; the
    chosen setting's fold-0 model (the reference fit) is tested."""
    xa = torch.cat([t.xs, t.xv]); ya = torch.cat([t.ys, t.yv])
    n, ns = len(xa), len(t.xs)
    rest = np.random.default_rng(77).permutation(ns)       # folds 1-3 cut the stored part
    folds = [np.arange(ns, n)] + [np.sort(rest[f::3]) for f in range(3)]
    vb = None
    tests = None
    for f, held in enumerate(folds):
        keep = np.setdiff1d(np.arange(n), held)
        xs, ys, xh, yh = xa[keep], ya[keep], xa[held], ya[held]
        Ys = torch.nn.functional.one_hot(ys, t.K).double()
        out_v, out_t = [], []
        for a in BACKOFF:
            Fs = sslr.readings(xs, xs, Ys, LADDER, a, False, self_loo=True)
            Fh = sslr.readings(xh, xs, Ys, LADDER, a, False)
            m = sslr.fit(xs, ys, Fs, GRID16, False, t.K, coef="shared")
            out_v += [b * len(held) for b, _ in sslr.score(m, xh, Fh, yh, False)]
            if f == 0:
                out_t += sslr.score(m, t.xt, sslr.readings(t.xt, xs, Ys, LADDER, a, False), t.yt, False)
        vb = np.array(out_v) if vb is None else vb + np.array(out_v)
        if f == 0:
            tests = out_t
    tags = [f"a={a:g} grid {g}" for a in BACKOFF for g in range(len(GRID16))]
    return [(v / n, tb, acc, tag + " 4-fold CV") for v, (tb, acc), tag in zip(vb, tests, tags)]


@idea(9999)
def reproduce_chosen(t):
    """The reference's chosen setting refitted alone (checks the shortcut used by 132, 133)."""
    a, s, tb0 = chosen(t)
    m, Y = fit_chosen(t, t.xs, t.ys, a, s)
    Ft = sslr.readings(t.xt, t.xs, Y, LADDER, a, False)
    (tb, acc), = sslr.score(m, t.xt, Ft, t.yt, False)
    return [(0.0, tb, acc, f"a={a:g} C={s[0]:g} Cc={s[1]:g} T={s[2]:g} dump {tb0:.4f}")]


@idea(132)
def refit_all(t):
    """The reference's validation choice, refitted on stored + validation examples
    (1000 instead of 750), with the validation examples also in the memory."""
    a, s, _ = chosen(t)
    xa = torch.cat([t.xs, t.xv]); ya = torch.cat([t.ys, t.yv])
    m, Ya = fit_chosen(t, xa, ya, a, s)
    Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)
    (tb, acc), = sslr.score(m, t.xt, Ft, t.yt, False)
    return [(0.0, tb, acc, f"a={a:g} C={s[0]:g} Cc={s[1]:g} T={s[2]:g} refit on stored+val")]


@idea(133)
def val_in_memory(t):
    """The reference's chosen model, but at test time the validation examples join the memory."""
    a, s, _ = chosen(t)
    m, _ = fit_chosen(t, t.xs, t.ys, a, s)
    xa = torch.cat([t.xs, t.xv]); ya = torch.cat([t.ys, t.yv])
    Ya = torch.nn.functional.one_hot(ya, t.K).double()
    Ft = sslr.readings(t.xt, xa, Ya, LADDER, a, False)
    (tb, acc), = sslr.score(m, t.xt, Ft, t.yt, False)
    return [(0.0, tb, acc, f"a={a:g} C={s[0]:g} Cc={s[1]:g} T={s[2]:g} +val memory")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("idea", type=int)
    ap.add_argument("name", help="MTEB task (cache/mteb/<name>.npz), e.g. minilm/<task>")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_device(args.device)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    t = Task(args.name, args.split)
    cand = IDEAS[args.idea](t)
    vb, tb, acc, tag = min(cand, key=lambda c: c[0])
    print(f"idea {args.idea} {args.name} split {args.split}: {tb:.4f} bits {"–" if acc is None else f"{100 * acc:.1f}"}% "
          f"{tag} ({time.time() - t0:.0f}s)")
    if args.dump and CACHE:
        np.savez_compressed(args.dump.replace(".json", ".npz"), **{
            k: v.cpu().numpy().astype(np.float32) if torch.is_tensor(v) else v for k, v in CACHE.items()})
    if args.dump:
        json.dump({"idea": args.idea, "task": args.name, "split": args.split,
                   "bits": tb, "acc": acc, "tag": tag, "val_bits": vb,
                   "seconds": time.time() - t0, "device": args.device}, open(args.dump, "w"), ensure_ascii=False,
                  default=float)


if __name__ == "__main__":
    import ideas                     # the registry lives in the module, not in __main__
    import ideas_s4, ideas_s5, ideas_s6, ideas_s7, ideas_s8, ideas_b, ideas_x, ideas_a, ideas_e2, ideas_x2, ideas_ml, ideas_combo  # noqa: F401,E401
    ideas.main()
