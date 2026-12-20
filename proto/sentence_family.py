"""Soft OR over sentences as families of the portfolio: so (embedding), sw (embedding and TF-IDF).

    python3 sentence_family.py bge:0 bge:1 nl_bge:0 new:0 [--tasks SUB]

logit = b + w·[x; TF-IDF] + τ log mean_i exp(v·s_i/τ), grid τ × λ, on the folds of family_dump.py.
Output in its format: results/families_or/<pool>/<task>_s<split>.npz (added_family.py or 0 1)."""
import argparse
import os
import time

import numpy as np
import torch

import ideas
from embed_units import embed_units
from embed_windows import DIR, HERE, Encoder
from sentence_pool import Pool, forward, train
from text_units import paragraphs, sentences

TAUS = (None, 2.0, 1.0, 0.5, 0.25)
LAMBDAS = np.logspace(-4.5, -2, 6)
STEPS = {None: 300}


def fit_predict(x, xe, sent, row_tr, row_ev, y, K, dev):
    """Log probabilities (settings, evaluation rows, K) after a fit on the training rows.

    x, xe: features of the two sets; sent: the embeddings; row_*: (indices into sent, row numbers)."""
    (it, rt), (ie, re_) = row_tr, row_ev
    mu, E = x.mean(0), sent[it]
    ms = E.mean(0)
    a, b = Pool(x - mu, E - ms, rt), Pool(xe - mu, sent[ie] - ms, re_)
    N, P = len(y), len(LAMBDAS)
    if a.x.shape[1] > N:                                # fewer rows than columns: coordinates in the row space
        g, U = torch.linalg.eigh(a.x @ a.x.T)
        keep = g > 1e-6 * g[-1]
        B = U[:, keep] / torch.sqrt(g[keep])
        B = a.x.T @ B
        ex = g[keep] / N
    else:
        ex, B = torch.linalg.eigh(a.x.T @ a.x / N)
    es, Vs = torch.linalg.eigh(a.E.T @ (a.E / a.size[a.row][:, None]) / N)
    for q in (a, b):
        q.x, q.E = q.x @ B, q.E @ Vs
    lam = torch.tensor(LAMBDAS, dtype=torch.float32, device=dev)
    M = torch.full((P, N), 1 / N, device=dev)
    pre = {"w": 1 / (ex.clamp(min=0) + lam[:, None])[:, :, None], "v": 1 / (es.clamp(min=0) + lam[:, None])[:, :, None],
           "b": torch.ones(P, 1, device=dev)}
    th = {"w": torch.zeros(P, a.x.shape[1], K, device=dev), "v": torch.zeros(P, a.E.shape[1], K, device=dev),
          "b": torch.zeros(P, K, device=dev), "q": torch.zeros(P, 1, device=dev)}
    out, worst = [], 0.0
    for tau in TAUS:
        th, rel = train(a, y, M, lam, th, pre, tau=tau, steps=STEPS.get(tau, 150))
        worst = max(worst, rel)
        with torch.no_grad():
            out.append(torch.log_softmax(forward(b, th, tau, False), -1).double())
    return torch.cat(out), worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--tasks", default="")
    args = ap.parse_args()
    import family_dump
    from ideas_x import texts
    w = family_dump.register()
    dev = "cuda"
    enc = Encoder(dev)
    torch.cuda.set_per_process_memory_fraction(5e9 / torch.cuda.get_device_properties(0).total_memory)
    for pool in args.pools:
        e, sp = pool.split(":")
        multi = DIR / (f"{e}_asks" if e == "new" else f"{e}_units")     # tasks with ≥ 10 % multi-sentence texts
        names = sorted(p.name[:-4] for p in multi.glob("*.npz") if args.tasks in p.name)
        own = (DIR / ("tasks.txt" if e == "bge" else f"{e}/tasks.txt")).read_text().split()
        out = HERE / "results" / "families_or" / e
        out.mkdir(parents=True, exist_ok=True)
        names = [n for n in names if n in own and n != "ArxivClassification.v2" and not (out / f"{n}_s{sp}.npz").exists()]
        t0, last = time.time(), 0.0
        for i, n in enumerate(names):
            torch.set_default_dtype(torch.float64)
            t = ideas.Task(n if e == "bge" else f"{e}/{n}", int(sp))
            xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
            ts, tv, tt = texts(t)
            ta = list(ts) + list(tv)
            S = [[s for p in paragraphs(q) for s in sentences(p)] for q in [*ta, *tt]]
            uniq = {}
            ix = [uniq.setdefault(s, len(uniq)) for q in S for s in q]
            sent = torch.as_tensor(embed_units(enc, list(uniq)), device=dev)[ix]
            row = np.repeat(np.arange(len(S)), [len(q) for q in S])
            N = len(xa)
            full = torch.cat([xa, t.xt]).float().to(dev)

            def part(rows):
                pos = np.full(len(S), -1)
                pos[rows] = np.arange(len(rows))
                j = np.flatnonzero(pos[row] >= 0)
                return torch.as_tensor(j, device=dev), torch.as_tensor(pos[row[j]], device=dev)

            jobs = [(np.setdiff1d(np.arange(N), h, assume_unique=True), h) for h in w._stratified_folds(ya.numpy(), n_folds=5, seed=13)]
            jobs.append((np.arange(N), N + np.arange(len(t.xt))))
            allt = ta + list(tt)
            ll, res, worst = {"so": 0.0, "sw": 0.0}, dict(K=t.K, y_test=t.yt.numpy(), names=np.array(["so", "sw"]), N=N), 0.0
            for keep, ev in jobs:
                torch.set_default_dtype(torch.float64)
                s = w.Split(xa[keep], ya[keep], t.K, [allt[j] for j in keep], torch.cat([xa, t.xt])[ev], [allt[j] for j in ev])
                Z, Ze = (v.float().to(dev) for v in family_dump._lex_features(s))
                torch.set_default_dtype(torch.float32)
                y = ya[keep].to(dev)
                for f in ("so", "sw"):
                    x, xe = full[keep], full[ev]
                    if f == "sw":
                        x, xe = torch.cat([x, Z], 1), torch.cat([xe, Ze], 1)
                    lp, rel = fit_predict(x, xe, sent, part(keep), part(ev), y, t.K, dev)
                    worst = max(worst, rel)
                    if ev[0] < N:
                        ll[f] = ll[f] + lp[:, torch.arange(len(ev), device=dev), ya[ev].to(dev)].sum(1).cpu()
                    else:
                        _, g = w._family_bma_from_ll(ll[f])
                        P = torch.einsum("g,gnk->nk", g, lp.cpu().exp())
                        if not torch.isfinite(P).all():
                            raise FloatingPointError(f"non-finite predictions: {f} {n}")
                        res[f"ll_{f}"], res[f"P_{f}"], res[f"sec_{f}"] = ll[f].numpy(), P.numpy().astype(np.float32), 0.0
            res["worst"] = worst
            tmp = out / f"{n}_s{sp}.tmp.npz"
            np.savez_compressed(tmp, **res)
            os.replace(tmp, out / f"{n}_s{sp}.npz")
            if time.time() - last >= 50 or i < 1 or i + 1 == len(names):
                last = time.time()
                print(f"[{time.strftime('%T')}] {pool} {i + 1}/{len(names)} {n}: relative gradient {worst:.1e}, "
                      f"{(last - t0) / 60:.1f} min, left {(last - t0) / (i + 1) * (len(names) - i - 1) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
