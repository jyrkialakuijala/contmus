"""Plain LR on BGE with (716) a prior covariance learned from other task families and (720b)
logits extrapolated to infinite data.   python3 prior_bench.py [--split 0]   (plan: idea_notes.md)

Saves results/prior_bench/s<split>.json: {task: {variant: [CV bits, test bits, choice]}}."""
import argparse
import itertools
import json
import time

import numpy as np
import torch

import ideas
from embed_windows import DIR, HERE
from ideas_summary import family
from sentence_weights import stratified

LAMBDAS = np.logspace(-5.5, -0.5, 11)
ALPHAS = (0.25, 0.5, 0.75, 0.9)
SHIFTS = (0.0, 0.25, 0.5, 1.0)


def fit(x, y, K, masks, steps=200):
    """Multinomial LR for every row mask × λ; W (masks, λ, d + 1, K) for centred x with a bias column.

    Accelerated gradient in the eigenbasis of the covariance, preconditioned by C/2 + λ, restarted."""
    e, V = torch.linalg.eigh(x.T @ x / len(x))
    z = torch.cat([x @ V, torch.ones(len(x), 1, device=x.device)], 1)
    e = torch.cat([e.clamp(min=0), torch.ones(1, device=x.device)])
    lam = torch.tensor(LAMBDAS, dtype=x.dtype, device=x.device)
    L, F = len(lam), len(masks)
    grow = (len(x) / masks.sum(1)).repeat_interleave(L)[:, None]             # C of a subset ⪯ C·n/n_subset
    M = (masks / masks.sum(1, keepdim=True)).repeat_interleave(L, 0)
    on = torch.ones(len(e), device=x.device)
    on[-1] = 0
    reg = lam.repeat(F)[:, None] * on
    P = 1 / (0.5 * e * grow + reg + 1e-9)
    Y = torch.nn.functional.one_hot(y, K).to(x.dtype)
    W = torch.zeros(F * L, z.shape[1], K, device=x.device)
    Q, t = W.clone(), torch.ones(F * L, device=x.device)
    grad = lambda W: z.T @ ((torch.softmax(z @ W, -1) - Y) * M[:, :, None]) + reg[:, :, None] * W
    for _ in range(steps):
        G = grad(Q)
        N = Q - P[:, :, None] * G
        t = torch.where((G * (N - W)).sum((1, 2)) > 0, torch.ones_like(t), t)
        t2 = (1 + torch.sqrt(1 + 4 * t * t)) / 2
        Q = N + ((t - 1) / t2)[:, None, None] * (N - W)
        W, t = N, t2
    res = float((P[:, :, None] * grad(W) ** 2).sum((1, 2)).max())
    W = torch.cat([V @ W[:, :-1], W[:, -1:]], 1)                             # back to the basis of x
    return W.view(F, L, -1, K), res


def logits(W, x):
    return torch.cat([x, torch.ones(len(x), 1, device=x.device)], 1) @ W


def bits(Z, y):
    """Bits of logits Z (…, rows, K), mean over rows."""
    return -torch.log_softmax(Z, -1).gather(-1, y.expand(Z.shape[:-1])[..., None])[..., 0].mean(-1) / np.log(2)


def held_out(Wf, x, folds):
    """Out-of-fold logits (λ, rows, K) from the fold models Wf (folds, λ, d + 1, K)."""
    Z = torch.empty(Wf.shape[1], len(x), Wf.shape[3], device=x.device)
    for f in range(len(Wf)):
        Z[:, folds == f] = logits(Wf[f], x[folds == f])
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    if dev == "cuda":                                  # shared with other programs
        torch.cuda.set_per_process_memory_fraction(3e9 / torch.cuda.get_device_properties(0).total_memory)
    names, data, res, resid = (DIR / "tasks.txt").read_text().split(), {}, {}, 0.0
    t0 = last = time.time()

    def progress(what, i, n):
        nonlocal last
        if time.time() - last >= 50 or i + 1 == n:
            last = time.time()
            print(f"[{time.strftime('%T')}] {what} {i + 1}/{n}, {(last - t0) / 60:.1f} min, residual {resid:.1e}", flush=True)

    cov_w, cov_x = {}, {}
    for i, n in enumerate(names):                      # pass 1: ridge, extrapolation, weight covariances
        t = ideas.Task(n, a.split)
        if t.K < 2:
            continue
        x, y = torch.cat([t.xs, t.xv]).float().to(dev), torch.cat([t.ys, t.yv]).long().to(dev)
        xt, yt, mu = t.xt.float().to(dev), t.yt.long().to(dev), x.mean(0)
        x, xt = x - mu, xt - mu
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F = int(folds.max()) + 1
        pairs = list(itertools.combinations(range(F), 2))
        masks = torch.stack([torch.ones(len(y), device=dev)] + [(folds != f).float() for f in range(F)]
                            + [((folds != f) & (folds != g)).float() for f, g in pairs])
        W, r = fit(x, y, t.K, masks)
        resid = max(resid, r)
        Z5 = held_out(W[1:F + 1], x, folds)
        inner = torch.stack([torch.stack([W[1 + F + k] for k, p in enumerate(pairs) if f in p]).mean(0) for f in range(F)])
        Z3 = held_out(inner, x, folds)                 # logits are linear in W: mean of the models = model of the mean
        Zt, Zt5 = logits(W[0], xt), logits(W[1:F + 1].mean(0), xt)
        cv = torch.stack([bits(Z5 + 3 * s * (Z5 - Z3), y) for s in SHIFTS])
        te = torch.stack([bits(Zt + 4 * s * (Zt - Zt5), yt) for s in SHIFTS])
        j = int(cv[0].argmin())
        k = int(cv.argmin())
        out = {"ridge": [float(cv[0, j]), float(te[0, j]), float(LAMBDAS[j])],
               "extrapolate": [float(cv.flatten()[k]), float(te.flatten()[k]), [SHIFTS[k // len(LAMBDAS)], float(LAMBDAS[k % len(LAMBDAS)])]]}
        for s, c, e in zip(SHIFTS, cv[:, j], te[:, j]):
            out[f"s={s}"] = [float(c), float(e), None]                       # fixed s at the ridge's λ
        res[n] = out
        w = W[0, j, :-1]
        w = w - w.mean(1, keepdim=True)
        cov_w[n], cov_x[n] = ((c / c.trace()).cpu() for c in (w @ w.T, x.T @ x))
        data[n] = [v.cpu() for v in (x, y, xt, yt, folds)] + [t.K]
        progress("ridge", i, len(names))

    fam = {n: family(n) for n in data}
    for i, n in enumerate(data):                       # pass 2: learned prior, own family left out
        x, y, xt, yt, folds, K = data[n]
        x, y, xt, yt, folds = (v.to(dev) for v in (x, y, xt, yt, folds))
        F, d = int(folds.max()) + 1, x.shape[1]
        masks = torch.stack([torch.ones(len(y), device=dev)] + [(folds != f).float() for f in range(F)])
        for what, cov in (("weights", cov_w), ("data", cov_x)):
            S = torch.stack([torch.stack([cov[m] for m in data if fam[m] == g]).mean(0) for g in sorted(set(fam.values()) - {fam[n]})]).mean(0)
            e, V = torch.linalg.eigh(S.to(dev) * d)
            best = res[n]["ridge"][:2] + [0.0]
            for al in ALPHAS:
                root = (V * torch.sqrt((1 - al) + al * e.clamp(min=0))) @ V.T
                W, r = fit(x @ root, y, K, masks)
                resid = max(resid, r)
                cv, te = bits(held_out(W[1:], x @ root, folds), y), bits(logits(W[0], xt @ root), yt)
                j = int(cv.argmin())
                res[n][f"{what} {al}"] = [float(cv[j]), float(te[j]), float(LAMBDAS[j])]
                if float(cv[j]) < best[0]:
                    best = [float(cv[j]), float(te[j]), al]
            res[n][what] = best
        progress("learned prior", i, len(data))
    out = HERE / "results" / "prior_bench"
    out.mkdir(exist_ok=True)
    (out / f"s{a.split}.json").write_text(json.dumps(res))
    print(f"largest residual {resid:.1e}", flush=True)
    report(res)


def report(res):
    from added_family import line, paired
    R = {n: {k: v[1] for k, v in r.items()} for n, r in res.items()}
    no = lambda t: family(t) != "legal: Diversity"
    print(f"{len(R)} tasks, ridge {np.mean([r['ridge'] for r in R.values()]):.4f} test bits; differences from ridge")
    for k in next(iter(R.values())):
        if k not in ("ridge", "s=0.0"):
            line(k, paired(R, k, "ridge"))
            line("    without Diversity", paired(R, k, "ridge", no))
    line("weights − data", paired(R, "weights", "data"))


if __name__ == "__main__":
    main()
