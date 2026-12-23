"""Scale-space LR with few, adaptive temperatures instead of the 16-level ladder.

The shared 16-level weights c chosen across 100 MTEB tasks (mteb_cvec_analysis.py)
are sparse: one positive level at τ ≈ 0.17·d₁, where d₁ is the median
leave-one-out nearest-neighbour distance (d = 2 − 2 cos) of the stored points,
plus a little negative weight on the cold levels and on the broadest level.
This script tests that description directly, on the MTEB splits of sslr.py:

  adaptive τ, c = 1        one reading at τ = 0.17·d₁, fixed weight 1, plus LR
  adaptive τ, 3 levels     readings at τ = 0.17·d₁/8, 0.17·d₁ and 0.905;
                           shared c with the sslr.py penalty (Σc → 1, Σ|c| → T)
  learned τ, 3 levels      the same 3 levels, but log τ is a parameter fitted
                           jointly with c, W and b (not convex; starts there);
                           a lighter grid: C_c ∈ {0.1, 1}, T = 1.5

against logistic regression (fine C grid) and "LR + 16 levels, shared c"
(copied from the --low-c sweep dump of the same split). C goes down to 0.03.

    python3 sslr_tau.py EmotionClassification.v2 --split 0 --dump out.json
    python3 sslr_tau.py minilm/EmotionClassification.v2 --split 0 --lowc-dump ... --dump ...
"""
import argparse
import json
import time

import numpy as np
import torch

import sslr

KAPPA = 0.17                         # τ / d₁ from the 16-level weights
BROAD = float(sslr.LADDER[-1])       # 0.905
CS = sslr.CS_READ_LOW                # 0.03 … 1000
CU, TS = sslr.CU, (1.25, 1.5)


def d1_median(xs):
    g = xs @ xs.T
    g.fill_diagonal_(-np.inf)
    return float(torch.median(2.0 - 2.0 * g.max(1).values))


class TauSSLR(torch.nn.Module):
    """z = b + W x + Σ_l c_l log p_l(x; τ_l), with log τ_l learned (G models side by side)."""

    def __init__(self, G, dim, K, tau0):
        super().__init__()
        L = len(tau0)
        self.W = torch.nn.Parameter(torch.zeros(G, dim, K))
        self.b = torch.nn.Parameter(torch.zeros(G, K))
        self.c = torch.nn.Parameter(torch.full((G, L), 1.0 / L))
        self.logtau = torch.nn.Parameter(torch.log(torch.tensor(tau0)).expand(G, L).clone())

    def read(self, D, Ys, prior, a, loo):
        tau = torch.exp(self.logtau)[:, :, None, None]             # (G, L, 1, 1)
        w = torch.exp(-D[None, None] / tau)                          # (G, L, nq, ns)
        if loo:
            if D.shape[0] != D.shape[1]:
                raise ValueError(f"TauSSLR.read: loo needs a square distance matrix, got {D.shape}")
            w = w * (1.0 - torch.eye(D.shape[0], dtype=w.dtype, device=w.device))
            prior = sslr.loo_prior(Ys)[None, None]                 # (1, 1, n, K), excludes own label
        p = (w @ Ys + a * prior) / (w.sum(-1, keepdim=True) + a)     # (G, L, nq, K)
        return torch.log(p.clamp_min(1e-12))

    def forward(self, x, D, Ys, prior, a, loo=False):
        z = self.b[:, None, :] + torch.einsum("nd,gdk->gnk", x, self.W)
        return z + torch.einsum("glnk,gl->gnk", self.read(D, Ys, prior, a, loo), self.c)

    def level_penalty(self, target):
        pen = sslr.SUM_RATIO * (self.c.sum(-1) - 1.0) ** 2
        return pen + (torch.sqrt(self.c ** 2 + 1e-6).sum(-1) - target) ** 2


def fit_tau(xs, ys, Ys, prior, a, tau0, grid):
    G, n = len(grid), len(xs)
    K = Ys.shape[1]
    m = TauSSLR(G, xs.shape[1], K, tau0)
    D = (2.0 - 2.0 * xs @ xs.T).clamp_min(0.0)
    lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in grid])
    lam_u = torch.tensor([1.0 / (2.0 * Cu * n) for _, Cu, _ in grid])
    target = torch.tensor([T for _, _, T in grid])
    opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=1500, tolerance_grad=1e-9,
                            tolerance_change=1e-13, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = m(xs, D, Ys, prior, a, loo=True)
        loss = (sslr.bits(z, ys, False).mean(1) * sslr.LN2
                + lam * ((m.W ** 2).sum((1, 2)) + (m.b ** 2).sum(1))
                + lam_u * m.level_penalty(target)).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return m


@torch.no_grad()
def score_tau(m, xq, xs, Ys, prior, a, y):
    D = (2.0 - 2.0 * xq @ xs.T).clamp_min(0.0)
    z = m(xq, D, Ys, prior, a)
    return list(zip(sslr.bits(z, y, False).mean(1).tolist(),
                    (z.argmax(-1) == y).double().mean(1).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="MTEB task (cache/mteb/<name>.npz), e.g. minilm/<task>")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--backoff", type=float, nargs="+", default=[0.001, 0.003])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lowc-dump", default=None, help="--low-c sweep dump to copy the 16 levels from")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_device(args.device)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    xs, ys, xv, yv, xt, yt, _ = next(sslr.splits(argparse.Namespace(
        data="mteb", name=args.name, split=args.split, runs=1)))
    T = lambda v, dt=torch.float64: torch.tensor(v, dtype=dt)
    xs, xv, xt = T(xs), T(xv), T(xt)
    K = int(max(ys.max(), yv.max(), yt.max())) + 1
    ys_, yv_, yt_ = T(ys, torch.long), T(yv, torch.long), T(yt, torch.long)
    Ys = torch.nn.functional.one_hot(ys_, K).double()
    prior = (Ys.sum(0) + 0.5) / (len(Ys) + 0.5 * K)
    d1 = d1_median(xs)
    tau3 = [KAPPA * d1 / 8.0, KAPPA * d1, BROAD]
    cand = {}

    def add(name, m, grid, vs, ts, extra=lambda g: ""):
        for g, ((C, Cu, Tt), (vb, _), (tb, acc)) in enumerate(zip(grid, vs, ts)):
            cand.setdefault(name, []).append(
                (vb, tb, acc, f"C={C:g}" + (f" Cc={Cu:g} T={Tt:g}" if Cu else "") + extra(g)))

    grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    m = sslr.fit(xs, ys_, None, grid, False, K)
    add("logistic regression", m, grid, sslr.score(m, xv, None, yv_, False),
        sslr.score(m, xt, None, yt_, False))
    for a in args.backoff:
        R = lambda xq, loo=False: sslr.readings(xq, xs, Ys, tau3, a, False, self_loo=loo)
        Fs, Fv, Ft = R(xs, True), R(xv), R(xt)
        grid = [(C, None, 0.0) for C in CS]
        f = lambda F: F[:, :, 1:2]
        m = sslr.fit(xs, ys_, f(Fs), grid, False, K, fixed=[1.0])
        add("adaptive τ, c = 1", m, grid, sslr.score(m, xv, f(Fv), yv_, False),
            sslr.score(m, xt, f(Ft), yt_, False), lambda g: f" a={a:g} τ={tau3[1]:.3g}")
        grid = [(C, Cu, Tt) for C in CS for Cu in CU for Tt in TS]
        m = sslr.fit(xs, ys_, Fs, grid, False, K, coef="shared")
        cs = m.c.detach().cpu().numpy()
        add("adaptive τ, 3 levels", m, grid, sslr.score(m, xv, Fv, yv_, False),
            sslr.score(m, xt, Ft, yt_, False),
            lambda g: f" a={a:g} c=" + ",".join(f"{x:+.2f}" for x in cs[g]))
        grid = [(C, Cu, 1.5) for C in CS for Cu in (0.1, 1.0)]   # lighter: the fit reads n² per step
        m = fit_tau(xs, ys_, Ys, prior, a, tau3, grid)
        tl = torch.exp(m.logtau).detach().cpu().numpy()
        cl = m.c.detach().cpu().numpy()
        add("learned τ, 3 levels", m, grid, score_tau(m, xv, xs, Ys, prior, a, yv_),
            score_tau(m, xt, xs, Ys, prior, a, yt_),
            lambda g: f" a={a:g} τ/d₁=" + ",".join(f"{x / d1:.3g}" for x in tl[g])
            + " c=" + ",".join(f"{x:+.2f}" for x in cl[g]))
    res = {}
    for name, c in cand.items():
        vb, tb, acc, tag = min(c, key=lambda t: t[0])
        res[name] = [(tb, acc, tag)]
    if args.lowc_dump:
        res["LR + 16 levels, shared c"] = json.load(open(args.lowc_dump))["res"]["LR + 16 levels, shared c"]
    print(f"{args.name} split {args.split}: d₁ = {d1:.3f}, {time.time() - t0:.0f}s")
    for k, v in res.items():
        print(f"  {k:<28}{v[0][0]:.4f}  {100 * v[0][1]:.1f}%  {v[0][2]}")
    if args.dump:
        json.dump({"what": f"MTEB {args.name}", "unit": "mteb", "runs": [0], "res": res,
                   "d1": d1}, open(args.dump, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
