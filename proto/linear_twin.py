"""How much of the champion's lead comes from its neighbour readings, and how much from its encoders?
Plain logistic regression on the inputs of j_me5l_m3_tap, with the same folds, evidence weights and solver.

    ../.venv/bin/python linear_twin.py fit fresh:0:FR_StanceClimate    # one task, one core; skipped if stored
    ../.venv/bin/python linear_twin.py items fresh:0 nl_bge:0          # items still to fit, for batchli
    ../.venv/bin/python linear_twin.py check fresh:0:FR_StanceClimate  # does the solver reproduce the stored LR?
    ../.venv/bin/python linear_twin.py report fresh:0 nl_bge:0 new:0

lin_all: [BGE; multilingual-e5-large; BGE-M3 at 2048 tokens; 0.5 × layer 16; TF-IDF]; lin_bge: [BGE; TF-IDF].
Results: results/linear_twin/<pool>/<task>_s<split>.npz. Plan: research/idea_notes.md."""
import json
import os
import sys
import time

import numpy as np

import champion as c

OUT = c.HERE / "results" / "linear_twin"
ARMS = ("lin_all", "lin_bge")


def blocks(task, split, t):
    """Training and test rows of the three stored encoders, in t's order."""
    import torch
    import ideas
    pre = "nl_" if t.name.startswith("nl_") else ""
    X = {}
    for key, norm in (("me5l", True), ("bgem3_2048", True), ("me5l_L16", False)):
        u = ideas.Task(f"{pre}{key}/{task}", split)
        if not all(torch.equal(getattr(u, k), getattr(t, k)) for k in ("ys", "yv", "yt")):
            raise ValueError(f"Label mismatch between {t.name} and {u.name}")
        X[key] = tuple(torch.nn.functional.normalize(v, dim=1) if norm else v for v in (torch.cat([u.xs, u.xv]), u.xt))
    return X


def fit(item, arms=ARMS):
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    import family_dump as fd
    import ideas
    import precond_fit
    from fusion_tap_family import TAP_BETA, _center_unit_fold
    from ideas_x import texts
    pool, split, task = item.split(":")
    path = OUT / pool / f"{task}_s{split}.npz"
    if path.exists() and arms == ARMS:
        return print(f"exists: {path}")
    t0, split = time.time(), int(split)
    w = fd.register()
    t = ideas.Task(task if pool == "bge" else f"{pool}/{task}", split)
    xa, ya, X = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv]), blocks(task, split, t)
    N, grid = len(xa), [(g[0], 1.0, 0.0) for g in w.LR_GRID]
    ts, tv, tt = texts(t)
    ta = list(ts) + list(tv)

    def features(arm, s):
        if arm == "LR":
            return s.x, s.xe
        rows = lambda k: (X[k][0][s.rows], X[k][1] if s.rows_e is None else X[k][0][s.rows_e])
        parts = [(s.x, s.xe), s.get("lexz", lambda: fd._lex_features(s))]
        if arm == "lin_all":
            tap = _center_unit_fold(*rows("me5l_L16"))
            parts += [rows("me5l"), rows("bgem3_2048"), tuple(TAP_BETA * v for v in tap)]
        return tuple(torch.cat([p[i] for p in parts], 1) for i in (0, 1))

    def predict(arm, s, g):
        """The champion's solver with readings that are all zero: logistic regression with a free bias."""
        x, xe = features(arm, s)
        m = precond_fit.fit(x, s.y, torch.zeros(len(x), s.K, 2), g, s.K, [])
        if float(m.grad.max()) > 1e-4:
            print(f"  not converged: {arm} {task} gradient {float(m.grad.max()):.1e}", flush=True)
        with torch.no_grad():
            return torch.log_softmax(m(xe, torch.zeros(len(xe), s.K, 2)), -1)

    res = dict(K=t.K, N=N, y_test=t.yt.numpy())
    if t.K >= 2:
        ll, part, kept = dict.fromkeys(arms, 0.0), path.with_suffix(".part.npz"), {}         # kept if the run is paused
        if part.exists() and arms == ARMS:
            with np.load(part) as z:
                kept = {k: z[k] for k in z.files}
        for f, held in enumerate(w._stratified_folds(ya.numpy(), n_folds=5, seed=13)):
            keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
            s = w.Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep], xa[held], [ta[i] for i in held])
            s.rows, s.rows_e = keep, held
            for a in arms:
                if f"{a}_{f}" not in kept:
                    kept[f"{a}_{f}"] = predict(a, s, grid)[:, torch.arange(len(held)), ya[held]].sum(1).numpy()
                    if arms == ARMS:
                        part.parent.mkdir(parents=True, exist_ok=True)
                        np.savez(part.with_suffix(".tmp.npz"), **kept)
                        os.replace(part.with_suffix(".tmp.npz"), part)
                ll[a] = ll[a] + torch.as_tensor(kept[f"{a}_{f}"])
        s = w.Split(xa, ya, t.K, ta, t.xt, list(tt))
        s.rows, s.rows_e = np.arange(N), None
        for a in arms:
            _, wa, ga = w._active_subset(w._family_bma_from_ll(ll[a])[1], grid)
            P = torch.einsum("g,gnk->nk", wa, predict(a, s, ga).exp())
            if not torch.isfinite(P).all() or not torch.isfinite(ll[a]).all():
                raise FloatingPointError(f"non-finite in {a}")
            res |= {f"ll_{a}": ll[a].numpy(), f"P_{a}": P.numpy().astype(np.float32)}
    if arms != ARMS:
        return res
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)
    path.with_suffix(".part.npz").unlink(missing_ok=True)
    print(f"stored {path.name}: N={N} K={t.K} seconds={time.time() - t0:.1f}")             # no score before the report


def check(item):
    pool, split, task = item.split(":")
    r = fit(item, ("LR",))
    z = np.load(c.OUT / "loo" / pool / f"{task}_s{split}.npz")
    print(f"{task}: largest difference from the stored LR: evidence {np.abs(r['ll_LR'] - z['ll_LR']).max():.2e} nats, "
          f"probability {np.abs(r['P_LR'] - z['P_LR']).max():.2e}")


def load(pool, split, task):
    a, b = OUT / pool / f"{task}_s{split}.npz", c.OUT / "loo" / pool / f"{task}_s{split}.npz"
    if not a.exists() or not b.exists():
        return None
    a, b = np.load(a), np.load(b)
    if not np.array_equal(a["y_test"], b["y_test"]):
        raise ValueError(f"Different rows for {task}")
    return {k: b[k] for k in b.files} | {k: a[k] for k in a.files}


def report(pools):
    from added_family import family, line, paired
    from portfolios import score
    fused, out = "j_me5l_m3_tap", {}
    mixes = {"LR on BGE": ("LR",), "lin_bge": ("lin_bge",), "jc": ("jc",), "lin_all": ("lin_all",), "fused": (fused,),
             "fused + lin_all": (fused, "lin_all"), "champion": c.FAMS, "champion + lin_all": c.FAMS + ("lin_all",)}
    for pool, split in (p.split(":") for p in pools):
        names, R = sorted(set(c.pool_tasks(pool))), {}
        for n in names:
            d = load(pool, split, n)
            if d is not None and int(d["K"]) >= 2:
                R[n] = {"K": int(d["K"])} | {m: score(d, c.uniform(v))[0] for m, v in mixes.items()}
        out[f"{pool}:{split}"] = R
        print(f"\n== {pool}:{split}: {len(R)} of {len(names)} tasks (tasks with one class left out)")
        print("  " + "  ".join(f"{m} {np.mean([r[m] for r in R.values()]):.4f}" for m in mixes))
        if len(R) < 2:
            continue
        line("  fused − lin_all (the readings)", paired(R, "fused", "lin_all"))
        line("  lin_all − lin_bge (the encoders)", paired(R, "lin_all", "lin_bge"))
        line("  fused + lin_all − fused", paired(R, "fused + lin_all", "fused"))
        line("  fused + lin_all − champion", paired(R, "fused + lin_all", "champion"))
        for nm, keep in (("K = 2", lambda t: R[t]["K"] == 2), ("K 3–20", lambda t: 2 < R[t]["K"] <= 20),
                         ("K > 20", lambda t: R[t]["K"] > 20), ("without Diversity", lambda t: family(t) != "legal: Diversity")):
            if sum(map(keep, R)) > 1:
                line(f"    fused − lin_all, {nm}", paired(R, "fused", "lin_all", keep))
    (c.HERE / "results" / "linear_twin.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "items":
        for pool, split in (p.split(":") for p in args):
            for n in sorted(set(c.pool_tasks(pool))):
                if not (OUT / pool / f"{n}_s{split}.npz").exists():
                    print(f"{pool}:{split}:{n}")
    elif what == "report":
        report(args)
    else:
        for a in args:
            {"fit": fit, "check": check}[what](a)
