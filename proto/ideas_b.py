"""Baselines and controls (section 17 of research/improvements.md) in the ideas harness:
each returns candidates (validation bits, test bits, accuracy, tag) chosen on validation
like every idea, so Δ against idea 0 says how far the baseline is from the reference."""
import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, fit_score, idea, lr_probs
from ideas_s4 import d1_median, peak_index
from ideas_s5 import prior_of


def nl_acc(P, y):
    P = 0.999 * P + 0.001 / P.shape[1]
    yy = y.cpu().numpy() if torch.is_tensor(y) else y
    return float(-np.log2(P[np.arange(len(yy)), yy]).mean()), float((P.argmax(1) == yy).mean())


def sk_probs(m, X, K):
    P = np.zeros((len(X), K))
    P[:, m.classes_] = m.predict_proba(X)
    return P


def np3(t):
    return t.xs.cpu().numpy(), t.xv.cpu().numpy(), t.xt.cpu().numpy(), t.ys.cpu().numpy()


def sk_grid(t, make, settings, tag):
    xs, xv, xt, ys = np3(t)
    out = []
    for s in settings:
        m = make(s).fit(xs, ys)
        vb, _ = nl_acc(sk_probs(m, xv, t.K), t.yv)
        tb, acc = nl_acc(sk_probs(m, xt, t.K), t.yt)
        out.append((vb, tb, acc, f"{tag} {s}"))
    return out


@idea(3210)
def lr_baseline(t):
    """Plain LR on the fine C grid (the reference's own control, chosen on validation)."""
    m = sslr.fit(t.xs, t.ys, None, [(C, None, 0.0) for C in sslr.CS_FINE], False, t.K)
    vs, ts = sslr.score(m, t.xv, None, t.yv, False), sslr.score(m, t.xt, None, t.yt, False)
    return [(vb, tb, acc, f"LR C={C:g}") for C, (vb, _), (tb, acc) in zip(sslr.CS_FINE, vs, ts)]


@idea(321)
def gradient_boosting(t):
    """Gradient boosting (sklearn HistGradientBoosting, LightGBM-like) on the top 64 PCs;
    learning rate 0.05/0.1, depth 3/6, early stopping on an internal split."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    xs, xv, xt, ys = np3(t)
    p = PCA(min(64, *xs.shape), random_state=0).fit(xs)
    Z = [p.transform(x) for x in (xs, xv, xt)]
    out = []
    for lr in (0.05, 0.1):
        for d in (3, 6):
            m = HistGradientBoostingClassifier(learning_rate=lr, max_depth=d, max_iter=400,
                                               early_stopping=True, random_state=0).fit(Z[0], ys)
            vb, _ = nl_acc(sk_probs(m, Z[1], t.K), t.yv)
            tb, acc = nl_acc(sk_probs(m, Z[2], t.K), t.yt)
            out.append((vb, tb, acc, f"GBT lr={lr} depth={d}"))
    return out


@idea(324)
def knn_tuned(t):
    """kNN classifier with k ∈ {1, 3, 5, 10, 20, 50} (distance-unweighted), Laplace smoothing
    with α ∈ {0.1, 1} per class."""
    D = [dist(x, t.xs) for x in (t.xv, t.xt)]
    out = []
    for k in (1, 3, 5, 10, 20, 50):
        k = min(k, len(t.xs))
        for al in (0.1, 1.0):
            res = []
            for Dq in D:
                nb = torch.topk(Dq, k, 1, largest=False).indices
                P = ((t.Ys[nb].sum(1) + al) / (k + al * t.K)).cpu().numpy()
                res.append(P)
            vb, _ = nl_acc(res[0], t.yv)
            tb, acc = nl_acc(res[1], t.yt)
            out.append((vb, tb, acc, f"kNN k={k} α={al}"))
    return out


@idea(328)
def nadaraya_watson(t):
    """The kernel estimator alone: one reading exp(−d/τ) over the 16 ladder levels × backoff
    {0.001, 0.003, 0.03}, no LR; τ and a chosen on validation."""
    out = []
    for a in BACKOFF + (0.03,):
        _, Fv, Ft = t.F(a)
        for j, tau in enumerate(LADDER):
            pv, pt = Fv[:, :, j].exp().cpu().numpy(), Ft[:, :, j].exp().cpu().numpy()
            vb, _ = nl_acc(pv / pv.sum(1, keepdims=True), t.yv)
            tb, acc = nl_acc(pt / pt.sum(1, keepdims=True), t.yt)
            out.append((vb, tb, acc, f"NW τ={tau:.3g} a={a:g}"))
    return out


@idea(325)
def knn_lr_mixture(t):
    """kNN-LR probability mixture at the adaptive τ = 0.17·d₁: (1 − λ) p_LR + λ p_kernel,
    λ ∈ {0.1, …, 0.9} and a ∈ {0.001, 0.003}, chosen on validation."""
    _, pv, pt = lr_probs(t)
    tau = 0.17 * d1_median(t)
    out = []
    for a in BACKOFF:
        _, Fv, Ft = t.F(a, np.array([tau]))
        kv, kt = Fv[:, :, 0].exp(), Ft[:, :, 0].exp()
        for lam in np.arange(0.1, 0.91, 0.1):
            vb, _ = nl_acc(((1 - lam) * pv + lam * kv).cpu().numpy(), t.yv)
            tb, acc = nl_acc(((1 - lam) * pt + lam * kt).cpu().numpy(), t.yt)
            out.append((vb, tb, acc, f"mix λ={lam:.1f} a={a:g}"))
    return out


@idea(326)
def gp_classifier(t):
    """Gaussian process classifier (sklearn, Laplace approximation, RBF kernel with learned
    length scale, one-vs-rest) on the top 32 PCs."""
    from sklearn.decomposition import PCA
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    xs, xv, xt, ys = np3(t)
    p = PCA(min(32, *xs.shape), random_state=0).fit(xs)
    Z = [p.transform(x) for x in (xs, xv, xt)]
    m = GaussianProcessClassifier(ConstantKernel(1.0) * RBF(1.0), random_state=0, n_restarts_optimizer=0).fit(Z[0], ys)
    vb, _ = nl_acc(sk_probs(m, Z[1], t.K), t.yv)
    tb, acc = nl_acc(sk_probs(m, Z[2], t.K), t.yt)
    return [(vb, tb, acc, "GPC RBF (32 PCs)")]


@idea(327)
def kernel_svm(t):
    """RBF SVM with Platt scaling (sklearn SVC probability=True), γ = 1/(2·0.17·d₁)·{½, 1, 2},
    C ∈ {1, 10}."""
    from sklearn.svm import SVC
    g0 = 1.0 / (2 * 0.17 * d1_median(t))
    xs, xv, xt, ys = np3(t)
    out = []
    for gm in (0.5, 1.0, 2.0):
        for C in (1.0, 10.0):
            m = SVC(C=C, gamma=g0 * gm, probability=True, random_state=0).fit(xs, ys)
            vb, _ = nl_acc(sk_probs(m, xv, t.K), t.yv)
            tb, acc = nl_acc(sk_probs(m, xt, t.K), t.yt)
            out.append((vb, tb, acc, f"SVM γ×{gm} C={C}"))
    return out


@idea(329)
def prototype_net(t):
    """Prototype network: class means, p ∝ exp(−d(x, μ_k)/τ), τ on the 16-level ladder
    (chosen on validation), backoff 0.01 to π."""
    mu = (t.Ys.T @ t.xs) / t.Ys.sum(0)[:, None].clamp_min(1)
    mu = mu / mu.norm(dim=1, keepdim=True).clamp_min(1e-12)
    prior = prior_of(t)
    out = []
    for tau in LADDER:
        res = []
        for x in (t.xv, t.xt):
            P = 0.99 * torch.softmax(-dist(x, mu) / tau + torch.log(prior), 1) + 0.01 * prior
            res.append(P.cpu().numpy())
        vb, _ = nl_acc(res[0], t.yv)
        tb, acc = nl_acc(res[1], t.yt)
        out.append((vb, tb, acc, f"prototypes τ={tau:.3g}"))
    return out


@idea(330)
def label_propagation_baseline(t):
    """Label spreading over the kNN graph (k = 10) of stored + validation + test points,
    α ∈ {0.5, 0.9, 0.99}, weights at the 0.17·d₁ level; no LR."""
    from ideas_s4 import label_propagation
    xa = torch.cat([t.xs, t.xv, t.xt])
    ns, nv = len(t.xs), len(t.xv)
    Y0 = torch.zeros(len(xa), t.K)
    Y0[:ns] = t.Ys
    prior = prior_of(t)
    out = []
    for al in (0.5, 0.9, 0.99):
        Fm = label_propagation(t, xa, Y0, LADDER[peak_index(t)], alpha=al, iters=60)
        P = (Fm.clamp_min(0) + 0.01 * prior) / (Fm.clamp_min(0).sum(1, keepdim=True) + 0.01)
        vb, _ = nl_acc(P[ns:ns + nv].cpu().numpy(), t.yv)
        tb, acc = nl_acc(P[ns + nv:].cpu().numpy(), t.yt)
        out.append((vb, tb, acc, f"label spreading α={al}"))
    return out


@idea(331)
def random_forest(t):
    """Random forest (500 trees, max_features √d / 0.1·d, min leaf 1/5)."""
    from sklearn.ensemble import RandomForestClassifier
    return sk_grid(t, lambda s: RandomForestClassifier(500, max_features=s[0], min_samples_leaf=s[1],
                                                       n_jobs=2, random_state=0),
                   [("sqrt", 1), ("sqrt", 5), (0.1, 1), (0.1, 5)], "RF")


@idea(332)
def mlp_dropout(t):
    """One hidden layer (256 ReLU units) with dropout 0.5 and weight decay ∈ {1e-4, 1e-3,
    1e-2}, Adam 200 epochs full batch; chosen on validation."""
    out = []
    for wd in (1e-4, 1e-3, 1e-2):
        g = torch.Generator(device="cpu").manual_seed(0)
        dim = t.xs.shape[1]
        W1 = torch.nn.Parameter((torch.randn(dim, 256, generator=g, dtype=torch.float64, device="cpu") / np.sqrt(dim)).to(torch.get_default_device()))
        b1 = torch.nn.Parameter(torch.zeros(256))
        W2 = torch.nn.Parameter(torch.zeros(256, t.K))
        b2 = torch.nn.Parameter(torch.zeros(t.K))
        opt = torch.optim.AdamW([W1, b1, W2, b2], lr=3e-3, weight_decay=wd)
        drop = torch.nn.Dropout(0.5)
        f = lambda x, train: (drop(torch.relu(x @ W1 + b1)) if train else torch.relu(x @ W1 + b1)) @ W2 + b2
        for ep in range(200):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(f(t.xs, True), t.ys).backward()
            opt.step()
        with torch.no_grad():
            pv, pt = torch.softmax(f(t.xv, False), 1), torch.softmax(f(t.xt, False), 1)
        vb, _ = nl_acc(pv.cpu().numpy(), t.yv)
        tb, acc = nl_acc(pt.cpu().numpy(), t.yt)
        out.append((vb, tb, acc, f"MLP wd={wd:g}"))
    return out


@idea(333)
def lr_poly(t):
    """LR on [x, degree-2 products of the top 16 PCs] (136 extra features), fine C grid."""
    mu = t.xs.mean(0)
    V = torch.linalg.svd(t.xs - mu, full_matrices=False).Vh[:16]
    iu = torch.triu_indices(16, 16)

    def f(x):
        z = (x - mu) @ V.T
        q = (z[:, :, None] * z[:, None, :])[:, iu[0], iu[1]]
        return torch.cat([x, q / (q.std(0) + 1e-9) * 0.05], 1)
    xs, xv, xt = f(t.xs), f(t.xv), f(t.xt)
    m = sslr.fit(xs, t.ys, None, [(C, None, 0.0) for C in sslr.CS_FINE], False, t.K)
    vs, ts = sslr.score(m, xv, None, t.yv, False), sslr.score(m, xt, None, t.yt, False)
    return [(vb, tb, acc, f"LR+poly C={C:g}") for C, (vb, _), (tb, acc) in zip(sslr.CS_FINE, vs, ts)]


@idea(334)
def two_lr_mixture(t):
    """A mixture of two LRs with a logistic gate (all on x), fitted by gradient (L-BFGS) with
    L2 at C ∈ CS_READ_LOW."""
    out = []
    dim, K, n = t.xs.shape[1], t.K, len(t.xs)
    for C in sslr.CS_READ_LOW:
        g = torch.Generator(device="cpu").manual_seed(1)
        P = torch.nn.Parameter((0.01 * torch.randn(dim, 2 * K + 1, generator=g, dtype=torch.float64, device="cpu")).to(torch.get_default_device()))
        b = torch.nn.Parameter(torch.zeros(2 * K + 1))
        opt = torch.optim.LBFGS([P, b], lr=1.0, max_iter=500, line_search_fn="strong_wolfe")

        def lp(x):
            z = x @ P + b
            g1 = torch.nn.functional.logsigmoid(z[:, -1:])
            g0 = torch.nn.functional.logsigmoid(-z[:, -1:])
            return torch.logsumexp(torch.stack([g1 + torch.log_softmax(z[:, :K], 1),
                                                g0 + torch.log_softmax(z[:, K:2 * K], 1)]), 0)

        def closure():
            opt.zero_grad()
            loss = -lp(t.xs).gather(1, t.ys[:, None]).mean() + (P ** 2).sum() / (2 * C * n)
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            pv, pt = lp(t.xv).exp(), lp(t.xt).exp()
        vb, _ = nl_acc(pv.cpu().numpy(), t.yv)
        tb, acc = nl_acc(pt.cpu().numpy(), t.yt)
        out.append((vb, tb, acc, f"2-LR mixture C={C:g}"))
    return out


@idea(338)
def bayesian_lr(t):
    """Laplace-approximated Bayesian LR: the posterior predictive by the probit-style
    correction z / √(1 + π s²/8) with s² the per-class logit variance under a diagonal
    Hessian approximation; C on the fine grid."""
    m = sslr.fit(t.xs, t.ys, None, [(C, None, 0.0) for C in sslr.CS_FINE], False, t.K)
    out = []
    n = len(t.xs)
    with torch.no_grad():
        for g, C in enumerate(sslr.CS_FINE):
            P = torch.softmax(m(t.xs, None)[g], -1)
            h = (P * (1 - P)).T @ (t.xs ** 2) + 1.0 / (C * n) * n      # (K, dim) diagonal precision × n
            var = 1.0 / h
            res = []
            for x in (t.xv, t.xt):
                z = m(x, None)[g]
                s2 = (x ** 2) @ var.T
                res.append(torch.softmax(z / torch.sqrt(1 + np.pi * s2 / 8), -1).cpu().numpy())
            vb, _ = nl_acc(res[0], t.yv)
            tb, acc = nl_acc(res[1], t.yt)
            out.append((vb, tb, acc, f"Bayesian LR C={C:g}"))
    return out


@idea(340)
def bagged_lr(t):
    """20 bootstrap LRs averaged (probabilities), C on the fine grid; separates variance
    reduction from locality."""
    rng = np.random.default_rng(3)
    n = len(t.xs)
    grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    Pv, Pt = 0, 0
    for b in range(20):
        idx = torch.tensor(rng.integers(0, n, n))
        m = sslr.fit(t.xs[idx], t.ys[idx], None, grid, False, t.K)
        with torch.no_grad():
            Pv = Pv + torch.softmax(m(t.xv, None), -1) / 20
            Pt = Pt + torch.softmax(m(t.xt, None), -1) / 20
    out = []
    for g, C in enumerate(sslr.CS_FINE):
        vb, _ = nl_acc(Pv[g].cpu().numpy(), t.yv)
        tb, acc = nl_acc(Pt[g].cpu().numpy(), t.yt)
        out.append((vb, tb, acc, f"bagged LR C={C:g}"))
    return out


@idea(339)
def deep_kernel(t):
    """Deep kernel learning stand-in: a 64-unit tanh feature map trained jointly with an RBF
    kernel classifier over the stored set (leave-one-out kernel likelihood), then readings
    in that space with the reference grid."""
    from ideas import transformed
    g = torch.Generator(device="cpu").manual_seed(0)
    dim = t.xs.shape[1]
    A = torch.nn.Parameter((torch.randn(dim, 64, generator=g, dtype=torch.float64, device="cpu") / np.sqrt(dim)).to(torch.get_default_device()))
    eye = torch.eye(len(t.xs), dtype=torch.bool)
    prior = prior_of(t)
    opt = torch.optim.LBFGS([A], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")
    A0 = A.detach().clone()
    nz = lambda z: z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def closure():
        opt.zero_grad()
        z = nz(torch.tanh(t.xs @ A))
        w = torch.exp(-(2 - 2 * z @ z.T).clamp_min(0) / 0.1).masked_fill(eye, 0.0)
        p = (w @ t.Ys + 0.003 * prior) / (w.sum(1, keepdim=True) + 0.003)
        loss = -torch.log(p.gather(1, t.ys[:, None]).clamp_min(1e-12)).mean() + 0.01 * ((A - A0) ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    Ad = A.detach()
    return transformed(t, lambda x, t: torch.tanh(x @ Ad))


@idea(299)
def hashed_ctw(t):
    """A universal-coding style label predictor: sign bits of 16 random projections as a
    context, KT-estimator class counts per context with backoff over context prefixes
    (lengths 0 … 16, PPM-like blending with escape 1/(n + 1))."""
    g = torch.Generator(device="cpu").manual_seed(5)
    R = torch.randn(t.xs.shape[1], 16, generator=g, dtype=torch.float64, device="cpu").to(torch.get_default_device())
    bits = lambda x: ((x @ R) > 0).long().cpu().numpy()
    bs = bits(t.xs)
    ys = t.ys.cpu().numpy()
    from collections import defaultdict
    tables = [defaultdict(lambda: np.zeros(t.K)) for _ in range(17)]
    for b, y in zip(bs, ys):
        for L in range(17):
            tables[L][tuple(b[:L])][y] += 1

    def predict(x):
        out = []
        for b in bits(x):
            p = np.full(t.K, 1.0 / t.K)
            for L in range(17):
                c = tables[L].get(tuple(b[:L]))
                if c is None:
                    break
                n = c.sum()
                e = 1.0 / (n + 1)
                p = e * p + (1 - e) * (c + 0.5) / (n + 0.5 * t.K)
            out.append(p)
        return np.array(out)
    vb, _ = nl_acc(predict(t.xv), t.yv)
    tb, acc = nl_acc(predict(t.xt), t.yt)
    return [(vb, tb, acc, "hashed context model")]
