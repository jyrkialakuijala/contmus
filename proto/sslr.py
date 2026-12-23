"""Scale-space logistic regression: logistic regression whose logits also read
the stored samples through softmax-like attention at several temperatures.

For a query x and class (or intent) k,

    z_k(x) = b_k + w_k·x + Σ_j c_kj · f_kj(x)

where f_kj is the key–value reading at temperature τ_j, in log space:

    p_kj(x) = (Σ_i e^{−d(x, x_i)/τ_j} y_ik + a·π_k) / (Σ_i e^{−d(x, x_i)/τ_j} + a)
    f_kj    = logit p_kj    (multi-label: a yes/no outcome per intent)
            = log p_kj      (single label: then softmax over k)

The readings of all levels are mixed linearly (in log space) with free
weights c_k, regularized towards Σ_j c_kj = 1 and, more mildly, towards a
total size Σ_j |c_kj| = T (T = 1.25 or 1.5, i.e. room for a contrast of
about +1.125/−0.125 or +1.25/−0.25 in total):

    penalty = (‖w‖² + ‖b‖²)/(2Cn)
              + [R·(Σ_j c_kj − 1)² + (Σ_j |c_kj| − T)²] / (2C_c n)

with R = 100 (the sum is held R times more firmly than the size; |c| is
smoothed as √(c² + 10⁻⁶)). With --size-target 0 the second term is ‖c‖²,
a pull towards 0, instead. The
weights start uniform (1/L). With b = w = 0 and Σc = 1 the model is the
signed log-space ladder of nlupp.py / banking77.py with a fixed cosine
metric; without readings it is plain logistic regression (free b). The
readings are computed once (leave-one-out for the training queries), so each
fit is convex apart from the size term: full-batch L-BFGS, the whole grid at once, with C and C_c chosen on a held-out quarter
of the training set.

    python3 sslr.py nlupp banking mid --runs 10
    python3 sslr.py banking77 bge-base-en-v1.5 --shots 10 --runs 5
    python3 sslr.py nlupp hotels mid --runs 10 --run-ids 3 --dump r3.json   # one split
    python3 sslr.py nlupp hotels mid --fixed                                # fixed weights only
    python3 sslr.py mteb EmotionClassification.v2 --sweep --runs 1         # MTEB sweep task
    python3 sslr.py --merge r*.json x                                       # table of dumps
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

import nlupp

LADDER = 0.005 * 2.0 ** (np.arange(16) / 2.0)          # 0.005 … 0.905
CS = (0.1, 1.0, 10.0, 100.0, 1000.0)          # for b and w in plain LR
CS_FINE = tuple(10.0 ** np.arange(-1.5, 3.75, 0.25))   # plain LR in the --extra controls
CS_READ = (10.0, 100.0, 1000.0)               # for b and w with readings (0.1 for "only")
CS_READ_LOW = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0)   # --low-c: down to the LR range
CU1 = (0.1, 10.0)                             # C_c for one level
CU = (0.03, 0.1, 1.0)                         # C_c for several levels
SUM_RATIO = 100.0                             # pull towards Σc = 1 relative to pull towards 0
LN2 = float(np.log(2.0))


def loo_prior(ys, smooth=0.5, multilabel=False):
    """Per-row prior excluding that row: (S − y_n + smooth) / (n − 1 + smooth·K).

    For multilabel outcomes each intent is a separate yes/no question, so the
    denominator is n − 1 + 2·smooth. With n = 1 this is the smoothed uniform.
    """
    n, K = ys.shape
    denom = (n - 1) + (2.0 * smooth if multilabel else smooth * K)
    return (ys.sum(0, keepdim=True) - ys + smooth) / max(float(denom), 1e-12)


@torch.no_grad()
def readings(xq, xs, ys, taus, a, multilabel, self_loo=False):
    """(nq, K, L) log-space readings of the stored samples (xs, ys) at each τ.

    Distances are squared Euclidean distances; for unit-norm rows this is
    exactly ``2 - 2 * cos``, so normalised embeddings are unaffected.
    """
    if xq.ndim != 2 or xs.ndim != 2 or xq.shape[1] != xs.shape[1]:
        raise ValueError(f"readings: feature mismatch {xq.shape} vs {xs.shape}")
    if len(xs) == 0 or ys.shape[0] != len(xs):
        raise ValueError(f"readings: {len(xs)} stored rows but ys has shape {ys.shape}")
    taus = torch.as_tensor(taus, dtype=xq.dtype, device=xq.device)
    if taus.ndim != 1 or len(taus) == 0 or not torch.isfinite(taus).all() or (taus <= 0).any():
        raise ValueError(f"readings: taus must be positive and finite, got {taus}")
    if not (a >= 0):
        raise ValueError(f"readings: backoff a must be >= 0, got {a}")
    if self_loo and len(xq) != len(xs):
        raise ValueError(f"readings: self_loo needs one query per stored row, got {len(xq)} vs {len(xs)}")
    # With self_loo the backoff prior must also exclude the query's own label,
    # or it leaks at cold temperatures where the kernel weights are near zero.
    prior = loo_prior(ys, multilabel=multilabel) if self_loo else \
        (ys.sum(0) + 0.5) / (len(ys) + (1.0 if multilabel else 0.5 * ys.shape[1]))
    d = ((xq * xq).sum(1, keepdim=True) + (xs * xs).sum(1) - 2.0 * xq @ xs.T).clamp_min(0.0)
    out = []
    for t in taus:
        w = torch.exp(-d / t)
        if self_loo:
            w.fill_diagonal_(0.0)
        p = (w @ ys + a * prior) / (w.sum(1, keepdim=True) + a)
        if multilabel:
            p = p.clamp(1e-9, 1 - 1e-9)
            out.append(torch.log(p) - torch.log1p(-p))
        else:
            out.append(torch.log(p.clamp_min(1e-12)))
    return torch.stack(out, 2)


class SSLR(torch.nn.Module):
    """z = Σ_j c_j f_j + b + W x; c free, regularized towards Σc = 1 and in size.

    G models (one per hyperparameter setting of the grid) are held side by
    side and fitted together: their losses are separate, so one L-BFGS run
    on the sum solves each of them, with one batched GPU operation per step.

    Without readings (L = 0) this is logistic regression with a free bias.
    With readings, b and W are penalized too, so the fit starts from the
    uniform log-space ladder and the linear part models what it leaves over.
    """

    def __init__(self, G, dim, K, L, use_x=True, coef="per-class", fixed=None):
        super().__init__()
        self.use_x, self.L, self.shared = use_x, L, coef == "shared" or fixed is not None
        self.W = torch.nn.Parameter(torch.zeros(G, dim, K)) if use_x else None
        self.b = torch.nn.Parameter(torch.zeros(G, K))
        if fixed is not None:                  # fixed level weights, the same for every class
            self.c = torch.tensor(fixed).expand(G, -1)
            self.fixed = True
        else:
            self.c = torch.nn.Parameter(torch.full((G, L) if self.shared else (G, K, L), 1.0 / L)) \
                if L else None
            self.fixed = False
        # Classes never (or always) seen in a multilabel fit: held at their
        # smoothed frequency. Buffers so they follow .to()/device moves.
        self.register_buffer("const", torch.zeros(K, dtype=torch.bool), persistent=False)
        self.register_buffer("const_logit", torch.zeros(K), persistent=False)

    def forward(self, x, F):
        z = self.b[:, None, :].expand(-1, len(x), -1)
        if self.use_x:
            z = z + torch.einsum("nd,gdk->gnk", x, self.W)
        if self.L:
            if self.shared:
                z = z + torch.einsum("nkl,gl->gnk", F, self.c)
            else:                              # batched over classes: (k,n,l) @ (k,l,g)
                z = z + torch.bmm(F.permute(1, 0, 2), self.c.permute(1, 2, 0)).permute(2, 1, 0)
        if bool(self.const.any()):            # intent never (or always) seen: smoothed frequency
            z = torch.where(self.const, self.const_logit, z)
        return z

    def penalty(self):
        """Per model: ‖W‖² (+ ‖b‖² when there are readings)."""
        out = 0.0
        if self.W is not None:
            out = out + (self.W ** 2).sum((1, 2))
        if self.L:
            out = out + (self.b ** 2).sum(1)
        return out

    def level_penalty(self, target):
        """Per model: R·Σ_k(Σ_j c_kj − 1)² + Σ_k(Σ_j |c_kj| − T)², or + ‖c‖² where T = 0."""
        if self.c is None or self.fixed:
            return torch.zeros(self.b.shape[0], dtype=self.b.dtype, device=self.b.device)
        c = self.c if not self.shared else self.c[:, None, :]
        pen = SUM_RATIO * ((c.sum(-1) - 1.0) ** 2).sum(1)
        size = torch.sqrt(c * c + 1e-6).sum(-1)
        to_size = ((size - target[:, None]) ** 2).sum(1)
        to_zero = (c * c).sum((1, 2))
        return pen + torch.where(target > 0, to_size, to_zero)

    def mean_abs(self):
        c = self.c if not self.shared else self.c[:, None, :]
        return c.abs().sum(-1).mean(1)


def bits(z, y, multilabel):
    """(G, n) code lengths in bits."""
    if multilabel:
        return torch.nn.functional.binary_cross_entropy_with_logits(
            z, y.expand_as(z), reduction="none").sum(-1) / LN2
    G, n, K = z.shape
    return torch.nn.functional.cross_entropy(
        z.reshape(G * n, K), y.repeat(G), reduction="none").reshape(G, n) / LN2


def _grad_norms(m, x, y, F, lam, lam_u, target, multilabel):
    """Per-model L2 gradient norm of the exact objective (shape (G,))."""
    m.zero_grad()
    loss = (bits(m(x, F), y, multilabel).mean(1) * LN2 + lam * m.penalty()
            + lam_u * m.level_penalty(target)).sum()
    loss.backward()
    G = m.b.shape[0]
    sq = torch.zeros(G, dtype=m.b.dtype, device=m.b.device)
    for p in m.parameters():
        if p.grad is not None:
            sq = sq + (p.grad.detach() ** 2).reshape(G, -1).sum(1)
    m.zero_grad()
    return torch.sqrt(sq)


def _fit_sub(x, y, F, grid, multilabel, K, history_size=50, max_iter=1500, init=None, **kw):
    """Fit one homogeneous batch of models with L-BFGS; returns (model, grad_norms)."""
    G = len(grid)
    m = SSLR(G, x.shape[1], K, F.shape[2] if F is not None else 0, **kw)
    if init is not None:
        with torch.no_grad():
            if m.W is not None and init.get("W") is not None:
                m.W.copy_(init["W"])
            m.b.copy_(init["b"])
            if m.c is not None and not m.fixed and init.get("c") is not None:
                m.c.copy_(init["c"])
    if multilabel:
        pos = y.sum(0)
        m.const = (pos == 0) | (pos == len(y))
        pi = (pos + 0.5) / (len(y) + 1.0)
        m.const_logit = torch.log(pi) - torch.log1p(-pi)
    n = len(x)
    dev, dt = x.device, x.dtype
    lam = torch.tensor([1.0 / (2.0 * C * n) for C, _, _ in grid], dtype=dt, device=dev)
    lam_u = torch.tensor([1.0 / (2.0 * (Cu or C) * n) for C, Cu, _ in grid], dtype=dt, device=dev)
    target = torch.tensor([T for _, _, T in grid], dtype=dt, device=dev)
    opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=max_iter, tolerance_grad=1e-9,
                            tolerance_change=1e-13, history_size=history_size,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (bits(m(x, F), y, multilabel).mean(1) * LN2 + lam * m.penalty()
                + lam_u * m.level_penalty(target)).sum()
        loss.backward()
        return loss
    opt.step(closure)
    gn = _grad_norms(m, x, y, F, lam, lam_u, target, multilabel)
    return m, gn


def fit(x, y, F, grid, multilabel, K, batch_by_c=True, polish_tol=1e-4, **kw):
    """grid: list of (C, C_c, T). Returns the G = len(grid) models.

    When readings F are present and G > 1, grouping by C avoids heterogeneous L2 curvatures
    (C ∈ [0.03, 1000]) hijacking one shared L-BFGS line search, and any model whose gradient
    norm remains above polish_tol receives a warm-started solo polish. This fixes the
    batched-vs-lone convergence gap (research/analyses.md §167) with the exact same objective.
    """
    G = len(grid)
    if F is None or not batch_by_c or G <= 1:
        m, gn = _fit_sub(x, y, F, grid, multilabel, K,
                         history_size=20 if F is None else 50, **kw)
        m.grad_norms = gn
        return m

    m = SSLR(G, x.shape[1], K, F.shape[2], **kw)
    if multilabel:
        pos = y.sum(0)
        m.const = (pos == 0) | (pos == len(y))
        pi = (pos + 0.5) / (len(y) + 1.0)
        m.const_logit = torch.log(pi) - torch.log1p(-pi)

    groups = {}
    for g, entry in enumerate(grid):
        groups.setdefault(entry[0], []).append(g)

    gn_all = torch.zeros(G, dtype=m.b.dtype, device=m.b.device)
    for idxs in groups.values():
        sub_grid = [grid[g] for g in idxs]
        sub, gn = _fit_sub(x, y, F, sub_grid, multilabel, K, history_size=50, **kw)
        with torch.no_grad():
            for j, g in enumerate(idxs):
                if m.W is not None:
                    m.W[g].copy_(sub.W[j])
                m.b[g].copy_(sub.b[j])
                if m.c is not None and not m.fixed:
                    m.c[g].copy_(sub.c[j])
                gn_all[g] = gn[j]

    if polish_tol is not None:
        for g in range(G):
            if float(gn_all[g]) > polish_tol:
                init = {
                    "W": m.W[g:g + 1].detach().clone() if m.W is not None else None,
                    "b": m.b[g:g + 1].detach().clone(),
                    "c": m.c[g:g + 1].detach().clone() if (m.c is not None and not m.fixed) else None,
                }
                solo, sgn = _fit_sub(x, y, F, [grid[g]], multilabel, K,
                                     history_size=50, max_iter=500, init=init, **kw)
                with torch.no_grad():
                    if m.W is not None:
                        m.W[g].copy_(solo.W[0])
                    m.b[g].copy_(solo.b[0])
                    if m.c is not None and not m.fixed:
                        m.c[g].copy_(solo.c[0])
                    gn_all[g] = sgn[0]
    m.grad_norms = gn_all
    return m


@torch.no_grad()
def score(m, x, F, y, multilabel):
    """Per model: (bits, micro-F1 or accuracy)."""
    z = m(x, F)
    b = bits(z, y, multilabel).mean(1).tolist()
    if multilabel:
        pred = (z >= 0).double()
        tp = (pred * y).sum((1, 2))
        f1 = (2 * tp / (pred.sum((1, 2)) + y.sum()).clamp_min(1.0)).tolist()
        return list(zip(b, f1))
    return list(zip(b, (z.argmax(-1) == y).double().mean(1).tolist()))


def settings_fixed(n_levels):
    """Fixed level weights: one temperature, and τ, 2τ with a small to moderate contrast."""
    out = [("logistic regression", [], dict())]
    out += [("LR + one temperature, c = 1", [j], dict(fixed=[1.0])) for j in (6, 8, 10, 12)]
    for hi in (1.01, 1.1, 1.25):
        out += [(f"LR + τ, 2τ fixed {hi:+g}/{1 - hi:+g}", [j, j + 2], dict(fixed=[hi, 1 - hi]))
                for j in (6, 8, 10, 12)]
    return out


def settings_sweep(n_levels):
    """The lighter set for the MTEB sweep: τ ∈ {0.08, 0.16, 0.32}."""
    js = (8, 10, 12)
    out = [("logistic regression", [], dict())]
    out += [("LR + one temperature", [j], dict()) for j in js]
    out += [("LR + one temperature, c = 1", [j], dict(fixed=[1.0])) for j in js]
    out += [("LR + τ, 2τ fixed +1.01/-0.01", [j, j + 2], dict(fixed=[1.01, -0.01])) for j in js]
    out += [("LR + two temperatures (τ, 2τ)", [j, j + 2], dict()) for j in js]
    out += [("LR + 16 levels, shared c", list(range(n_levels)), dict(coef="shared"))]
    return out


def settings_extra(n_levels):
    """Controls (--extra): LR on a fine C grid, and the shared ladder with 16, 8 or 4 levels.
    main() adds LR + temperature scaling, LR + kNN mixture and the validation gate."""
    every = list(range(n_levels))
    return [("logistic regression", [], dict()),
            ("LR + 16 levels, shared c", every, dict(coef="shared")),
            ("LR + 8 levels, shared c", every[::2], dict(coef="shared")),
            ("LR + 4 levels, shared c", every[::4], dict(coef="shared"))]


def settings_lowc(n_levels):
    """--low-c: LR (fine C grid) and the 16-level shared ladder with C down to 0.03."""
    return [("logistic regression", [], dict()),
            ("LR + 16 levels, shared c", list(range(n_levels)), dict(coef="shared"))]


def mean_bits(logp, y):
    """Mean code length in bits of log-probabilities (n, K) or (G, n, K)."""
    return (-logp.gather(-1, y.expand(logp.shape[:-1]).unsqueeze(-1)).squeeze(-1)).mean(-1) / LN2


def settings(n_levels):
    """(name, which τ indices, model kwargs). One-τ settings are expanded per τ."""
    every = list(range(n_levels))
    out = [("logistic regression", [], dict())]
    out += [("LR + one temperature", [j], dict()) for j in (6, 8, 10, 12, 14)]     # τ 0.04 … 0.64
    out += [("LR + two temperatures (τ, 2τ)", [j, j + 2], dict()) for j in (6, 8, 10, 12)]
    out += [("LR + 16 levels, per-class c", every, dict()),
            ("LR + 16 levels, shared c", every, dict(coef="shared")),
            ("16 levels only, per-class c", every, dict(use_x=False))]
    return out


def splits(args):
    """Yields (label, xs, ys, xv, yv, xt, yt, multilabel) per run, as numpy."""
    if args.data == "nlupp":
        x, y, fold, _ = nlupp.load(args.name, "BAAI/bge-base-en-v1.5")
        for r in range(args.runs):
            pair = np.isin(fold, [2 * r, 2 * r + 1])
            tr, te = (pair, ~pair) if args.regime == "mid" else (~pair, pair)
            perm = np.random.default_rng(31_000 + r).permutation(np.flatnonzero(tr))
            nv = len(perm) // 4
            iv, it = perm[:nv], perm[nv:]
            yield x[it], y[it], x[iv], y[iv], x[te], y[te], True
    elif args.data == "mteb":                  # one split, made by mteb_sweep.py
        d = dict(np.load(pathlib.Path(__file__).parent / "cache" / "mteb" / f"{args.name}.npz"))
        if args.split:                         # a fresh halving of the pooled samples
            x = np.concatenate([d["xtr"], d["xte"]]); y = np.concatenate([d["ytr"], d["yte"]])
            q = np.random.default_rng(90_000 + args.split).permutation(len(y)); h = len(d["ytr"])
            d = dict(xtr=x[q[:h]], ytr=y[q[:h]], xte=x[q[h:]], yte=y[q[h:]])
        perm = np.random.default_rng(31_000 + args.split).permutation(len(d["ytr"]))
        nv = len(perm) // 4
        iv, it = perm[:nv], perm[nv:]
        seen, ys = np.unique(d["ytr"][it], return_inverse=True)   # classes seen in training only
        kv, kt = np.isin(d["ytr"][iv], seen), np.isin(d["yte"], seen)
        yv, yt = np.searchsorted(seen, d["ytr"][iv][kv]), np.searchsorted(seen, d["yte"][kt])
        yield d["xtr"][it], ys, d["xtr"][iv][kv], yv, d["xte"][kt], yt, False
    else:
        d = np.load(pathlib.Path(__file__).parent / "cache" / "banking77" / f"{args.name}.npz")
        xall, yall, xte, yte = d["xtr"], d["ytr"], d["xte"], d["yte"]
        K = int(yall.max()) + 1
        for s in range(args.runs):
            rng = np.random.default_rng(700_000 + s)
            if args.shots:
                sub = np.concatenate([rng.permutation(np.flatnonzero(yall == c))[:args.shots]
                                      for c in range(K)])
            else:
                sub = np.arange(len(yall))
            perm = rng.permutation(sub)
            nv = len(perm) // 4
            iv, it = perm[:nv], perm[nv:]
            yield xall[it], yall[it], xall[iv], yall[iv], xte, yte, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", choices=["nlupp", "banking77", "mteb"])
    ap.add_argument("name", nargs="?", help="nlupp: banking | hotels; banking77: encoder (npz name)")
    ap.add_argument("regime", nargs="?", default="mid", choices=["mid", "large"])
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--size-target", type=float, nargs="+", default=[1.25, 1.5],
                    help="Σ|c| the level weights are pulled towards (0: towards 0)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--backoff", type=float, nargs="+", default=[0.003, 0.01, 0.03])
    ap.add_argument("--fixed", action="store_true",
                    help="only fixed level weights (c = 1; τ, 2τ at +1.01/−0.01, +1.1/−0.1, +1.25/−0.25)")
    ap.add_argument("--sweep", action="store_true", help="the lighter setting list of the MTEB sweep")
    ap.add_argument("--extra", action="store_true",
                    help="controls: fine-C LR, temperature scaling, kNN mixture, 16/8/4 levels, gate")
    ap.add_argument("--low-c", action="store_true",
                    help="LR and 16 levels shared only, the readings model with C down to 0.03; gate")
    ap.add_argument("--split", type=int, default=0, help="mteb: 0 the original halving, else a reshuffle")
    ap.add_argument("--run-ids", type=int, nargs="+", default=None, help="only these runs")
    ap.add_argument("--dump", default=None, help="write the per-run results as JSON")
    ap.add_argument("--merge", nargs="+", default=None, help="print the table of these dumps")
    args = ap.parse_args()
    if args.merge:
        ds = []
        for f in args.merge:
            with open(f) as fh:
                ds.append(json.load(fh))
        res = {}
        for d in sorted(ds, key=lambda d: d["runs"][0]):
            for k, v in d["res"].items():
                res.setdefault(k, []).extend(v)
        table(ds[0]["what"], ds[0]["unit"], res)
        return
    torch.set_num_threads(args.threads)
    dev = args.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        print(f"warning: device {dev!r} requested but CUDA is unavailable; using CPU", flush=True)
        dev = "cpu"
    torch.set_default_device(dev)              # embeddings are cached: no model load needed
    torch.set_default_dtype(torch.float64)
    what = (f"NLU++ {args.name} {args.regime}" if args.data == "nlupp" else
            f"MTEB {args.name}" if args.data == "mteb" else
            f"Banking77 {args.name}, " + (f"{args.shots} per class" if args.shots else "full"))
    print(f"{what}: scale-space logistic regression, {args.runs} runs", flush=True)

    T = lambda a, dt=torch.float64: torch.tensor(a, dtype=dt, device=dev)
    res, runs_done = {}, []
    for r, (xs, ys, xv, yv, xt, yt, ml) in enumerate(splits(args)):
        if args.run_ids is not None and r not in args.run_ids:
            continue
        t0 = time.time()
        xs, xv, xt = T(xs), T(xv), T(xt)
        K = ys.shape[1] if ml else int(max(ys.max(), yv.max(), yt.max())) + 1
        Ys = T(ys) if ml else torch.nn.functional.one_hot(T(ys, torch.long), K).double()
        ys_, yv_, yt_ = (T(ys), T(yv), T(yt)) if ml else (T(ys, torch.long), T(yv, torch.long),
                                                         T(yt, torch.long))
        cand = {}
        for a in args.backoff:
            Fs = readings(xs, xs, Ys, LADDER, a, ml, self_loo=True)
            Fv = readings(xv, xs, Ys, LADDER, a, ml)
            Ft = readings(xt, xs, Ys, LADDER, a, ml)
            for name, js, kw in (settings_lowc if args.low_c else settings_extra if args.extra else settings_sweep if args.sweep
                                  else settings_fixed if args.fixed else settings)(len(LADDER)):
                if not js and a != args.backoff[0]:
                    continue                   # plain LR does not use the readings
                f = (lambda F: F[:, :, js]) if js else (lambda F: None)
                Cs = (CS_FINE if args.extra or args.low_c else CS) if not js else \
                    CS_READ_LOW if args.low_c else CS_READ if kw.get("use_x", True) else (0.1,)
                grid = [(C, Cu, T) for C in Cs
                        for Cu, T in ([(None, 0.0)] if not js or "fixed" in kw else
                                      [(cu, t) for cu in CU for t in args.size_target]
                                      if len(js) > 1 else [(cu, 0.0) for cu in CU1])]
                m = fit(xs, ys_, f(Fs), grid, ml, K, **kw)
                vs, ts = score(m, xv, f(Fv), yv_, ml), score(m, xt, f(Ft), yt_, ml)
                if args.extra and not js:      # keep the validation-best LR for the controls
                    with torch.no_grad():
                        g = int(np.argmin([v[0] for v in vs]))
                        lv = torch.log_softmax(m(xv, None)[g], -1)
                        lt = torch.log_softmax(m(xt, None)[g], -1)
                        for s in np.exp(np.linspace(np.log(0.25), np.log(4.0), 81)):
                            cand.setdefault("LR + temperature scaling", []).append(
                                (mean_bits(torch.log_softmax(lv * s, -1), yv_).item(),
                                 mean_bits(torch.log_softmax(lt * s, -1), yt_).item(),
                                 ts[g][1], f"C={grid[g][0]:.3g} s={s:.3g}"))
                size = m.mean_abs().tolist() if len(js) > 1 else [0.0] * len(grid)
                for (C, Cu, T), (vb, _), (tb, acc), sz in zip(grid, vs, ts, size):
                    tag = f"C={C:g}" + (f" Cc={Cu:g}" if Cu else "") + (f" T={T:g}" if T else "") + \
                          (f" Σ|c|={sz:.2f}" if len(js) > 1 else "") + \
                          (f" a={a:g}" if js else "") + \
                          (f" τ={LADDER[js[0]]:.3g}" if len(js) in (1, 2) else "")
                    cand.setdefault(name, []).append((vb, tb, acc, tag))
            if args.extra:                     # p = (1 − α) p_LR + α p_read(τ), α and τ on validation
                with torch.no_grad():
                    for j in (6, 8, 10, 12):
                        for al in (0.03, 0.1, 0.2, 0.3, 0.5):
                            mix = lambda l, F: torch.logaddexp(l + np.log(1 - al),
                                                               F[:, :, j] + np.log(al))
                            pv, pt = mix(lv, Fv), mix(lt, Ft)
                            cand.setdefault("LR + kNN mixture (prob.)", []).append(
                                (mean_bits(pv, yv_).item(), mean_bits(pt, yt_).item(),
                                 (pt.argmax(-1) == yt_).double().mean().item(),
                                 f"α={al:g} a={a:g} τ={LADDER[j]:.3g}"))
        best = {}
        for name, c in cand.items():
            vb, tb, acc, tag = best[name] = min(c, key=lambda t: t[0])
            res.setdefault(name, []).append((tb, acc, tag))
        if args.extra or args.low_c:           # LR or the 16-level ladder, whichever wins validation
            gn = min(("logistic regression", "LR + 16 levels, shared c"), key=lambda k: best[k][0])
            res.setdefault("gate: LR or 16 levels", []).append(
                (best[gn][1], best[gn][2], "LR" if gn == "logistic regression" else "16 levels"))
        print(f"  run {r}: {len(xs)} stored + {len(xv)} validation, {len(xt)} test, "
              f"{time.time() - t0:.0f}s", flush=True)
        if args.dump:
            with open(args.dump, "w") as fh:
                json.dump({"what": what, "unit": args.data, "runs": runs_done + [r], "res": res},
                          fh, ensure_ascii=False)
        runs_done.append(r)
    table(what, args.data, res)


def table(what, data, res):
    if "logistic regression" not in res or not res["logistic regression"]:
        raise ValueError("table: no 'logistic regression' runs to compare against")
    ref = np.array([t[0] for t in res["logistic regression"]])
    n = len(ref)
    unit = "bits/utterance" if data == "nlupp" else "bits/label"
    acc = "micro-F1" if data == "nlupp" else "accuracy"
    print(f"\n{what}, {n} runs; C, C_c, T, backoff a and τ chosen on validation\n")
    print(f"{'model':<34}{unit:>18}{acc:>10}{'vs LR':>18}   chosen")
    for name, v in res.items():
        b = np.array([t[0] for t in v]); f = np.array([t[1] for t in v]); dd = b - ref
        print(f"{name:<34}{b.mean():>10.3f} ± {b.std() / np.sqrt(len(b)):.3f}{100 * f.mean():>9.1f}%"
              f"{dd.mean():>+11.3f} ± {dd.std() / np.sqrt(len(dd)):.3f}   "
              + "; ".join(t[2] for t in v))


if __name__ == "__main__":
    main()
