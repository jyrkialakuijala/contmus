"""Does it help if a training row sees every class one vote short, not only its own?

A training reading leaves the row itself out, so its own class has n − 1 votes and every other class k all n_k. A test
row sees all votes of every class. Here every class is read with (n_k − 1)/n_k of its votes, for training and test rows
alike; the row's own class already is one short. The backoff prior uses counts reduced by one in every class.

    ../.venv/bin/python equal_votes.py random                       # labels without information: no arm may gain
    ../.venv/bin/python equal_votes.py fit ml_bgeen:0:MLIFlyTek_zh  # j_me5l_m3_tap with these readings; resumes per fold
    ../.venv/bin/python equal_votes.py fit ml_bgeen:0:MLMTOPIntent_en:now   # control: must equal the stored fit
    ../.venv/bin/python equal_votes.py report ml_bgeen:0:MLIFlyTek_zh …   # against the stored fits

Results: results/equal_votes/<pool>/<task>_s<split>.npz. Plan: research/idea_notes.md."""
import os
import sys
import time

import numpy as np
import torch

import champion as c

OUT, FUSED = c.HERE / "results" / "equal_votes", "j_me5l_m3_tap"


def equal_readings(D, Y, taus, a, loo=False):
    """ideas.readings_d with every class one vote short."""
    if loo and D.shape[0] != D.shape[1]:
        raise ValueError(f"equal_readings: loo needs a square distance matrix, got {D.shape}")
    n, K = Y.sum(0), Y.shape[1]
    short = (n - 1).clamp_min(0)
    share = short / n.clamp_min(1)
    votes = torch.where(Y > 0, torch.ones_like(Y), share.expand_as(Y)) if loo else share.expand(len(D), K)
    prior = (short + 0.5) / (short.sum() + 0.5 * K)
    out = []
    for tau in taus:
        w = torch.exp(-D / tau)
        if loo:
            w.fill_diagonal_(0.0)
        m = (w @ Y) * votes
        out.append(torch.log(((m + a * prior) / (m.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
    return torch.stack(out, 2)


def equal_from_x(xq, xs, ys, taus, a, multilabel, self_loo=False):
    """sslr.readings with every class one vote short."""
    if multilabel:
        raise ValueError("equal_from_x: one label per row only")
    d = ((xq * xq).sum(1, keepdim=True) + (xs * xs).sum(1) - 2.0 * xq @ xs.T).clamp_min(0.0)
    return equal_readings(d, ys, torch.as_tensor(taus, dtype=xq.dtype), a, self_loo)


def random():
    """The noise test of idea_notes.md (n = 400, 64 dimensions, 3 seeds): bits on 2000 new rows, floor log2 K."""
    import ideas
    import precond_fit
    grid = [(0.03, u, 4.0) for u in (0.03, 0.1, 1.0)]
    for K in (2, 10, 40):
        res = {}
        for seed in range(3):
            g = torch.Generator().manual_seed(seed)
            unit = lambda n: torch.nn.functional.normalize(torch.randn(n, 64, generator=g), dim=1)
            x, xe = unit(400), unit(2000)
            y, ye = torch.randint(K, (400,), generator=g), torch.randint(K, (2000,), generator=g)
            Y, D, De = torch.nn.functional.one_hot(y, K).double(), ideas.dist(x, x), ideas.dist(xe, x)
            for name, f in (("now", ideas.readings_d), ("equal votes", equal_readings)):
                F, Fe = f(D, Y, ideas.LADDER, 0.003, loo=True), f(De, Y, ideas.LADDER, 0.003)
                m = precond_fit.fit(x, y, F, grid, K, [(0, 16)])
                b = lambda L, t: -torch.log_softmax(L, -1)[:, torch.arange(len(t)), t].mean(1).detach() / np.log(2)
                res.setdefault(name, []).append(torch.stack([b(m(x, F), y), b(m(xe, Fe), ye)]))
        for name, r in res.items():
            r = torch.stack(r).mean(0)
            print(f"K={K:2d} floor {np.log2(K):.3f} {name:12s} train " + " / ".join(f"{v:.3f}" for v in r[0])
                  + "  test " + " / ".join(f"{v:.3f}" for v in r[1]), flush=True)


def fit(item):
    pool, split, task, *arm = item.split(":")                                # "…:now" = control with the present readings
    if arm not in ([], ["now"]):
        raise ValueError(f"Unknown arm in {item}")
    path = (OUT / "now" if arm else OUT) / pool / f"{task}_s{split}.npz"
    if path.exists():
        return print(f"exists: {path}")
    torch.set_num_threads(1)
    import family_dump as fd
    import ideas
    import sslr
    from ideas_x import texts
    if not arm:
        ideas.readings_d, sslr.readings = equal_readings, equal_from_x       # read by champion.fusion and family_dump
    t0, split, part = time.time(), int(split), path.with_suffix(".part.npz")
    w = fd.register()
    t = ideas.Task(task if pool == "bge" else f"{pool}/{task}", split)
    xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
    N, predict = len(xa), c.fusion(w, t, task, split)
    ts, tv, tt = texts(t)
    ta, kept = list(ts) + list(tv), {}
    if part.exists():
        with np.load(part) as z:
            kept = {k: z[k] for k in z.files}
    path.parent.mkdir(parents=True, exist_ok=True)
    for f, held in enumerate(w._stratified_folds(ya.numpy(), n_folds=5, seed=13)):
        if f"fold{f}" in kept:
            continue
        keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
        s = w.Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep], xa[held], [ta[i] for i in held])
        s.rows, s.rows_e = keep, held
        kept[f"fold{f}"] = predict(FUSED, s, w.G24)[:, torch.arange(len(held)), ya[held]].sum(1).numpy()
        np.savez(part.with_suffix(".tmp.npz"), **kept)
        os.replace(part.with_suffix(".tmp.npz"), part)
        print(f"fold {f + 1} of 5, {time.time() - t0:.0f} s", flush=True)
    ll = torch.as_tensor(sum(kept[f"fold{f}"] for f in range(5)))
    s = w.Split(xa, ya, t.K, ta, t.xt, list(tt))
    s.rows, s.rows_e = np.arange(N), None
    _, wa, ga = w._active_subset(w._family_bma_from_ll(ll)[1], w.G24)
    P = torch.einsum("g,gnk->nk", wa, predict(FUSED, s, ga).exp())
    if not torch.isfinite(P).all() or not torch.isfinite(ll).all():
        raise FloatingPointError("non-finite")
    np.savez_compressed(path.with_suffix(".tmp.npz"), K=t.K, N=N, y_test=t.yt.numpy(), train_counts=ya.bincount(minlength=t.K).numpy(),
                        ll=ll.numpy(), P=P.numpy().astype(np.float32))
    os.replace(path.with_suffix(".tmp.npz"), path)
    part.unlink(missing_ok=True)
    print(f"stored {path.name}: N={N} K={t.K} seconds={time.time() - t0:.0f}")               # no score before the report


def report(items):
    d = []
    for item in items:
        pool, split, task = item.split(":")
        a = np.load(OUT / pool / f"{task}_s{split}.npz")
        z = np.load(c.OUT / "loo" / pool / f"{task}_s{split}.npz")
        y, r = a["y_test"], np.arange(len(a["y_test"]))
        if not np.array_equal(y, z["y_test"]):
            raise ValueError(f"Different rows for {task}")
        new, old = (-np.log2(np.clip(P[r, y], 1e-12, 1)) for P in (a["P"], z[f"P_{FUSED}"]))
        n, x = a["train_counts"][y], new - old
        d.append(x.mean())
        by = "  ".join(f"{nm} {x[m].sum() / len(x):+.4f}" for nm, m in (("1 row", n == 1), ("2–5", (n > 1) & (n < 6)), ("6+", n > 5)))
        print(f"{task:44s} K={int(a['K']):3d} now {old.mean():.4f} equal votes {new.mean():.4f} change {x.mean():+.4f}; from classes with {by}")
    print(f"mean change {np.mean(d):+.4f}, better {sum(v < 0 for v in d)}/{len(d)}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    what, args = sys.argv[1], sys.argv[2:]
    if what == "fit":
        for a in args:
            fit(a)
    else:
        {"random": random, "report": lambda: report(args)}[what]()
