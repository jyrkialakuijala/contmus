"""Analysis dumps (A ideas): one harness run per task that refits LR and the reference and
stores what the analyses need, in the .npz next to the json (CACHE)."""
import numpy as np
import torch

import sslr
from ideas import BACKOFF, CACHE, GRID16, LADDER, dist, fit_score, idea

NL2 = np.log(2.0)


def train_loss(m, x, F, y, grid):
    """Per model: training log loss (nats), L2 term, level term, and the gradient norm of the
    full objective (the convergence check)."""
    n = len(x)
    lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in grid])
    lam_u = torch.tensor([1.0 / (2.0 * (Cu or C) * n) for C, Cu, _ in grid])
    target = torch.tensor([T for _, _, T in grid])
    for p in m.parameters():
        p.grad = None
    ll = sslr.bits(m(x, F), y, False).mean(1) * sslr.LN2
    l2, lv = lam * m.penalty(), lam_u * m.level_penalty(target)
    (ll + l2 + lv).sum().backward()
    g = sum(p.grad.reshape(p.grad.shape[0], -1).pow(2).sum(1) for p in m.parameters()
            if p.grad is not None and p.grad.shape[0] == len(grid))
    return ll.detach(), l2.detach(), torch.as_tensor(lv).detach() * torch.ones(len(grid)), g.sqrt()


@torch.no_grad()
def probs(m, x, F):
    return torch.softmax(m(x, F), -1)


def refit_one(t, xs, ys, Fs, setting):
    """The chosen setting alone (G = 1)."""
    return sslr.fit(xs, ys, Fs, [setting], False, t.K, coef="shared")


@idea(90000)
def analysis_dump(t):
    """Not an improvement: the reference's choice, plus everything the analyses need."""
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    mlr = sslr.fit(t.xs, t.ys, None, lr_grid, False, t.K)
    vb = [b for b, _ in sslr.score(mlr, t.xv, None, t.yv, False)]
    gl = int(np.argmin(vb))
    CACHE["P_lr_t"] = probs(mlr, t.xt, None)[gl]
    CACHE["P_lr_v"] = probs(mlr, t.xv, None)[gl]
    CACHE["lr_C"] = np.array(sslr.CS_FINE[gl])
    ll, l2, _, gn = train_loss(mlr, t.xs, None, t.ys, lr_grid)
    CACHE["lr_train"] = torch.stack([ll, l2, gn], 1)                # (21, 3)

    cand, models, Cs = [], [], []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        c, m = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g}", coef="shared")
        cand += c
        models.append((a, m, Fs, Fv, Ft))
        Cs.append(m.c.detach())
        ll, l2, lv, gn = train_loss(m, t.xs, Fs, t.ys, GRID16)
        CACHE[f"ref_train_{a:g}"] = torch.stack([ll, l2, lv, gn], 1)   # (48, 4)
    CACHE["c_all"] = torch.cat(Cs)                                   # (96, 16)
    CACHE["vb_all"] = np.array([c[0] for c in cand])
    CACHE["tb_all"] = np.array([c[1] for c in cand])
    g = int(np.argmin(CACHE["vb_all"]))
    a, m, Fs, Fv, Ft = models[g // len(GRID16)]
    gi = g % len(GRID16)
    CACHE["chosen"] = np.array([g, a, *GRID16[gi][:1], GRID16[gi][1], GRID16[gi][2]])
    CACHE["P_ref_t"] = probs(m, t.xt, Ft)[gi]
    CACHE["P_ref_v"] = probs(m, t.xv, Fv)[gi]
    # the readings' own prediction at each level (for the level analyses)
    CACHE["Ft_true"] = Ft.gather(1, t.yt[:, None, None].expand(-1, 1, Ft.shape[2]))[:, 0]
    CACHE["Fs_true"] = Fs.gather(1, t.ys[:, None, None].expand(-1, 1, Fs.shape[2]))[:, 0]
    CACHE["ys"], CACHE["yv"], CACHE["yt"] = t.ys, t.yv, t.yt

    # near-duplicates: largest cosine of each stored / test example to the stored set
    S = t.xs @ t.xs.T
    S.fill_diagonal_(-1.0)
    CACHE["maxcos_s"] = S.max(1).values
    CACHE["maxcos_t"] = (t.xt @ t.xs.T).max(1).values
    CACHE["nn_same_t"] = (t.ys[(t.xt @ t.xs.T).argmax(1)] == t.yt).double()

    setting = GRID16[gi]
    # the negative part (58): test bits with the negative level weights set to 0, no refit
    with torch.no_grad():
        c0 = m.c.detach().clone()
        m.c.data[gi] = c0[gi].clamp_min(0.0)
        CACHE["neg_off_t"] = probs(m, t.xt, Ft)[gi]
        m.c.data.copy_(c0)
    # restarts (162): the chosen setting alone, from 3 random starts
    rs = []
    for seed in range(3):
        torch.manual_seed(seed)
        orig = sslr.SSLR.__init__

        def init(s, *args, **kw):
            orig(s, *args, **kw)
            with torch.no_grad():
                for p in s.parameters():
                    p.add_(0.1 * torch.randn(p.shape, device="cpu").to(p.device))
        sslr.SSLR.__init__ = init
        try:
            mm = refit_one(t, t.xs, t.ys, Fs, setting)
        finally:
            sslr.SSLR.__init__ = orig
        tb = sslr.score(mm, t.xt, Ft, t.yt, False)[0][0]
        rs.append(torch.cat([mm.c.detach()[0], torch.tensor([tb])]))
    mm = refit_one(t, t.xs, t.ys, Fs, setting)
    rs.append(torch.cat([mm.c.detach()[0], torch.tensor([sslr.score(mm, t.xt, Ft, t.yt, False)[0][0]])]))
    CACHE["restarts"] = torch.stack(rs)                               # (4, 17): 3 random + zero start

    # resampling of the stored set (37): 80 % subsamples without replacement (a bootstrap with
    # copies would let a row read its own copy), c and test bits of the chosen setting
    rng = np.random.default_rng(1234)
    bs, bP, bL = [], [], []
    for _ in range(8):
        idx = torch.as_tensor(np.sort(rng.permutation(len(t.ys))[:int(0.8 * len(t.ys))]))
        xs, ys = t.xs[idx], t.ys[idx]
        Ys = torch.nn.functional.one_hot(ys, t.K).double()
        R = lambda xq, loo=False: sslr.readings(xq, xs, Ys, LADDER, a, False, self_loo=loo)
        Fb_s = R(xs, True)
        mb = refit_one(t, xs, ys, Fb_s, setting)
        Ftb = R(t.xt)
        tb = sslr.score(mb, t.xt, Ftb, t.yt, False)[0][0]
        bs.append(torch.cat([mb.c.detach()[0], torch.tensor([tb])]))
        bP.append(probs(mb, t.xt, Ftb)[0].float())
        ml = sslr.fit(xs, ys, None, [lr_grid[gl]], False, t.K)
        bL.append(probs(ml, t.xt, None)[0].float())
    CACHE["bootstrap"] = torch.stack(bs)                              # (8, 17)
    CACHE["boot_P_ref"], CACHE["boot_P_lr"] = torch.stack(bP), torch.stack(bL)   # (8, nt, K): 386

    # de-duplicated stored set (41): drop stored rows with a cos > 0.98 partner (keep one)
    keep = torch.ones(len(t.ys), dtype=torch.bool)
    Sd = torch.triu(t.xs @ t.xs.T, 1)
    keep[(Sd > 0.98).any(0)] = False
    xs, ys = t.xs[keep], t.ys[keep]
    Ys = torch.nn.functional.one_hot(ys, t.K).double()
    R = lambda xq, loo=False: sslr.readings(xq, xs, Ys, LADDER, a, False, self_loo=loo)
    md = refit_one(t, xs, ys, R(xs, True), setting)
    CACHE["dedup"] = torch.cat([md.c.detach()[0],
                                torch.tensor([sslr.score(md, t.xt, R(t.xt), t.yt, False)[0][0],
                                              float((~keep).sum())])])
    return [(v, b, acc, tag + " [analysis dump]") for v, b, acc, tag in cand]


# ---------------------------------------------------------------- ablations (310, 311) and grids

from ideas import with_penalty                                       # noqa: E402
from ideas_s4 import ParamC, grid_model                             # noqa: E402


def make_nonneg(t):
    """Shared c = softplus(u) ≥ 0 (no surround), same level penalty."""
    def make(G, Fs):
        m = ParamC(G, t.xs.shape[1], t.K, Fs.shape[2])
        m.u = torch.nn.Parameter(torch.full((G, Fs.shape[2]), float(np.log(np.expm1(1.0 / Fs.shape[2])))))
        m.c_of = lambda: torch.nn.functional.softplus(m.u)
        return m
    return make


def ablate(t, linear=True, negative=True, backoff=True, high_c=False):
    from ideas import BACKOFF as B0
    grid = GRID16 if not high_c else [(C, Cu, T) for C, Cu, T in GRID16 if C >= 10] or \
        [(C, Cu, T) for C in (10.0, 30.0, 100.0) for Cu in (0.1, 1.0) for T in (1.25, 1.5)]
    backs = B0 if backoff else (1e-9,)
    cand = []
    for a in backs:
        Fs, Fv, Ft = t.F(a)
        if negative:
            c, _ = fit_score(t, Fs, Fv, Ft, grid, f" a={a:g}", coef="shared", use_x=linear)
            cand += c
        else:
            from ideas_s4 import fit_model, score_model
            mk = make_nonneg(t)
            m = mk(len(grid), Fs)
            if not linear:
                m.W.requires_grad_(False)                         # stays at its zero start
            m = fit_model(t, m, Fs, grid, None)
            cand += score_model(t, m, Fv, Ft, grid, f" a={a:g} c≥0")
    return cand


for _id, _kw, _doc in [
        (3100, dict(linear=False), "no linear part (readings + bias only)"),
        (3101, dict(negative=False), "no surround: c ≥ 0 (softplus)"),
        (3102, dict(backoff=False), "no backoff (a = 1e-9)"),
        (3103, dict(high_c=True), "C ≥ 10 only (the original sweep's range)"),
        (3110, dict(linear=False, negative=False), "no linear part and c ≥ 0"),
        (3111, dict(negative=False, backoff=False), "c ≥ 0 and no backoff"),
        (3112, dict(linear=False, backoff=False), "no linear part and no backoff")]:
    def _f(t, kw=_kw):
        return ablate(t, **kw)
    _f.__doc__ = "Ablation (310/311): " + _doc
    idea(_id)(_f)


@idea(3120)
def sensitivity(t):
    """312: the reference grid over a ∈ {0.0003, 0.001, 0.003, 0.01, 0.03} and ladder shifts
    ×{0.5, 1, 2}; every candidate's test bits stored for the sensitivity curves."""
    cand = []
    for shift in (0.5, 1.0, 2.0):
        for a in (0.0003, 0.001, 0.003, 0.01, 0.03):
            c, _ = fit_score(t, *t.F(a, np.asarray(LADDER) * shift), GRID16,
                             f" a={a:g} shift={shift:g}", coef="shared")
            cand += c
    CACHE["sens_v"] = np.array([c[0] for c in cand])
    CACHE["sens_t"] = np.array([c[1] for c in cand])
    CACHE["sens_tag"] = np.array([c[3] for c in cand])
    return cand


@idea(3170)
def validation_reseed(t):
    """317: the reference with the stored/validation division of the same training half
    redrawn (seed 1); the test set is unchanged."""
    xs = torch.cat([t.xs, t.xv]); ys = torch.cat([t.ys, t.yv])
    p = torch.as_tensor(np.random.default_rng(1).permutation(len(ys)))
    nv = len(t.yv)
    t.xv, t.yv, t.xs, t.ys = xs[p[:nv]], ys[p[:nv]], xs[p[nv:]], ys[p[nv:]]
    t.Ys = torch.nn.functional.one_hot(t.ys, t.K).double()
    t._F = {}
    from ideas import reference
    return reference(t)[0]


@idea(2350)
def loo_prior(t):
    """Found by the 235 audit: the training readings exclude the row's own kernel weight but
    not its label from the backoff prior π, so at cold levels a stored row still reads its own
    label (by 1/n_k of its class). Here each stored row's backoff uses π without itself."""
    from ideas import BACKOFF as B0, reference
    n, K = t.Ys.shape
    cnt = t.Ys.sum(0)
    prior = (cnt + 0.5) / (n + 0.5 * K)
    prior_loo = (cnt[None] - t.Ys + 0.5) / (n - 1 + 0.5 * K)          # (n, K)
    D = dist(t.xs, t.xs)

    def Fs(a):
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            w.fill_diagonal_(0.0)
            out.append(torch.log(((w @ t.Ys + a * prior_loo) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)
    for a in B0:
        _, Fv, Ft = t.F(a)
        t._F[(a, tuple(np.round(LADDER, 12)))] = (Fs(a), Fv, Ft)
    return [(v, b, acc, tag + " loo-prior") for v, b, acc, tag in reference(t)[0]]
