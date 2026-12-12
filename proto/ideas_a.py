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
    bs = []
    for _ in range(8):
        idx = torch.as_tensor(np.sort(rng.permutation(len(t.ys))[:int(0.8 * len(t.ys))]))
        xs, ys = t.xs[idx], t.ys[idx]
        Ys = torch.nn.functional.one_hot(ys, t.K).double()
        R = lambda xq, loo=False: sslr.readings(xq, xs, Ys, LADDER, a, False, self_loo=loo)
        Fb_s = R(xs, True)
        mb = refit_one(t, xs, ys, Fb_s, setting)
        tb = sslr.score(mb, t.xt, R(t.xt), t.yt, False)[0][0]
        bs.append(torch.cat([mb.c.detach()[0], torch.tensor([tb])]))
    CACHE["bootstrap"] = torch.stack(bs)                              # (8, 17)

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
