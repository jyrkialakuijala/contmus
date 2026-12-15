"""The remaining E ideas: 66, 134, 266, 278, 294."""
import json
import pathlib

import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, fit_score, idea, ref_cands, reference

HERE = pathlib.Path(__file__).parent


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


@idea(66)
def template_detector(t):
    """A task is 'templated' when its stored examples are near-copies of each other but the
    nearest copy often has another label: mean LOO 1-NN cosine ≥ 0.92 and LOO 1-NN accuracy
    ≤ majority rate + 0.05. There the readings are halved (F × 0.5 under the same Σ|c|
    target, i.e. half the reading strength); elsewhere the reference."""
    S = t.xs @ t.xs.T
    S.fill_diagonal_(-2.0)
    cos1, nn = S.max(1)
    acc1 = float((t.ys[nn] == t.ys).double().mean())
    maj = float(t.Ys.mean(0).max())
    templated = float(cos1.mean()) >= 0.92 and acc1 <= maj + 0.05
    if not templated:
        return [(v, b, a, tag + f" (not templated: cos {float(cos1.mean()):.2f}, 1-NN {acc1:.2f})")
                for v, b, a, tag in ref_cands(t)]
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *(F * 0.5 for F in t.F(a)), GRID16, f" a={a:g} templated ×0.5", coef="shared")
        cand += c
    return cand


def family_subspace(t, k=32):
    """Top-k directions of the class-mean contrasts of the other tasks in the same family
    (same encoder), from their cached stored halves."""
    from mteb_extra_summary import family
    enc = t.name.split("/")[0] if "/" in t.name else ""
    me = t.name.split("/")[-1]
    fam = family(me)
    rows = []
    for f in sorted((HERE / "cache" / "mteb" / enc).glob("*.npz")) if enc else sorted((HERE / "cache" / "mteb").glob("*.npz")):
        name = f.stem
        if name == me or family(name) != fam:
            continue
        d = np.load(f)
        x, y = d["xtr"], d["ytr"]
        mu = x.mean(0)
        for c in np.unique(y):
            rows.append(x[y == c].mean(0) - mu)
    if len(rows) < 2:
        return None, fam
    U = np.linalg.svd(np.array(rows), full_matrices=False)[2][:k].T
    return torch.as_tensor(U, dtype=torch.float64), fam


@idea(134)
def multitask_subspace(t):
    """Multi-task LR in prior form: the directions that separate classes in the other tasks of
    the same family get a weaker L2 penalty (features x + (s − 1) U Uᵀ x, s ∈ {2, 4}),
    readings unchanged; s chosen on validation together with the grid."""
    U, fam = family_subspace(t)
    if U is None:
        return [(v, b, a, tag + f" (no family peers: {fam})") for v, b, a, tag in ref_cands(t)]
    xs, xv, xt = t.xs, t.xv, t.xt
    F = {a: t.F(a) for a in BACKOFF}
    cand = []
    try:
        for s in (2.0, 4.0):
            boost = lambda x: x + (s - 1) * (x @ U) @ U.T
            t.xs, t.xv, t.xt = boost(xs), boost(xv), boost(xt)
            for a in BACKOFF:
                c, _ = fit_score(t, *F[a], GRID16, f" a={a:g} family {fam} ×{s:g}", coef="shared")
                cand += c
    finally:
        t.xs, t.xv, t.xt = xs, xv, xt
    return cand


@idea(266)
def unnormalized_lr(t):
    """266: the linear part on raw (not unit-normalized) MiniLM mean-pooled vectors, readings on
    the unit vectors as before (MiniLM tasks; cache minilm_raw; compare with 2610 on minilm)."""
    from ideas_x import other_encoder
    rs, rv, rt = other_encoder(t, "minilm_raw")
    F = {a: t.F(a) for a in BACKOFF}
    xs, xv, xt = t.xs, t.xv, t.xt
    t.xs, t.xv, t.xt = rs, rv, rt
    try:
        cand = []
        for a in BACKOFF:
            c, _ = fit_score(t, *F[a], GRID16, f" a={a:g} raw LR", coef="shared")
            cand += c
        return cand
    finally:
        t.xs, t.xv, t.xt = xs, xv, xt


@idea(278)
def tuned_whitening(t):
    """278: shrunk whitening (Σ + ε·λ̄ I)^(−1/2)(x − μ), unit rows, for both parts; ε ∈ {1, 0.1}
    (×mean eigenvalue) plus the unwhitened reference, chosen on validation."""
    mu = t.xs.mean(0)
    C = torch.cov((t.xs - mu).T)
    ev, V = torch.linalg.eigh(C)
    cand = [(v, b, a, tag + " ε=∞") for v, b, a, tag in ref_cands(t)]
    xs, xv, xt, F0 = t.xs, t.xv, t.xt, t._F
    try:
        for eps in (1.0, 0.1):
            Wm = V @ torch.diag((ev.clamp_min(0) + eps * ev.mean()) ** -0.5) @ V.T
            t.xs, t.xv, t.xt = (unit((x - mu) @ Wm) for x in (xs, xv, xt))
            t._F = {}
            for a in BACKOFF:
                c, _ = fit_score(t, *t.F(a), GRID16, f" a={a:g} ε={eps:g}", coef="shared")
                cand += c
    finally:
        t.xs, t.xv, t.xt, t._F = xs, xv, xt, F0
    return cand


@idea(294)
def platt_isotonic(t):
    """294: the reference's choice, recalibrated on validation by (a) temperature + per-class
    bias (vector scaling) and (b) isotonic regression one-vs-rest (renormalized); the
    calibrator is chosen by 2-fold cross-validation on the validation set."""
    from sklearn.isotonic import IsotonicRegression
    cand, where = reference(t)
    g = int(np.argmin([c[0] for c in cand]))
    a, gi, m = where[g]
    _, Fv, Ft = t.F(a)
    with torch.no_grad():
        zv, zt = m(t.xv, Fv)[gi], m(t.xt, Ft)[gi]
    yv, yt = t.yv, t.yt
    nl = lambda P, y: float(-torch.log2(P.gather(1, y[:, None]).clamp_min(1e-12)).mean())

    def vs_fit(z, y):
        T = torch.zeros(1, requires_grad=True); b = torch.zeros(z.shape[1], requires_grad=True)
        opt = torch.optim.LBFGS([T, b], max_iter=200, line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad()
            l = torch.nn.functional.cross_entropy(z * torch.exp(T) + b, y) + 1e-3 * (b ** 2).sum()
            l.backward()
            return l
        opt.step(cl)
        return lambda zz: torch.softmax(zz * torch.exp(T.detach()) + b.detach(), -1)

    def iso_fit(z, y):
        P = torch.softmax(z, -1).cpu().numpy()
        Y = torch.nn.functional.one_hot(y, z.shape[1]).cpu().numpy()
        f = [IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(P[:, k], Y[:, k])
             for k in range(z.shape[1])]

        def apply(zz):
            Q = torch.softmax(zz, -1).cpu().numpy()
            R = np.stack([f[k].predict(Q[:, k]) for k in range(zz.shape[1])], 1).clip(1e-4)
            return torch.as_tensor(R / R.sum(1, keepdims=True))
        return apply
    idx = torch.randperm(len(yv), generator=torch.Generator(device="cpu").manual_seed(0),
                         device="cpu").to(yv.device)
    h = len(idx) // 2
    folds = [(idx[:h], idx[h:]), (idx[h:], idx[:h])]
    cv = {}
    for name, fit in (("none", None), ("vector", vs_fit), ("isotonic", iso_fit)):
        if fit is None:
            cv[name] = nl(torch.softmax(zv, -1), yv)
            continue
        cv[name] = np.mean([nl(fit(zv[i], yv[i])(zv[j]), yv[j]) for i, j in folds])
    best = min(cv, key=cv.get)
    P = torch.softmax(zt, -1) if best == "none" else (vs_fit if best == "vector" else iso_fit)(zv, yv)(zt)
    acc = float((P.argmax(1) == yt).double().mean())
    return [(cv[best], nl(P, yt), acc, f"{cand[g][3]} calibrated: {best} (cv {cv[best]:.4f})")]
