"""The recommended model, 619 + e5 + j_me5l_m3_tap, in one program, and the A/B test of its
leave-one-out backoff prior.  One task per process, on the GPU or one CPU core.

    ../.venv/bin/python champion.py fit loo:new:0:Diversity2LegalBenchClassification   # prior:pool:split:task
    ../.venv/bin/python champion.py items new:0 nl_bge:0                               # pool:split:task, one per line
    ../.venv/bin/python champion.py report new:0 nl_bge:0                              # the two priors
    ../.venv/bin/python champion.py compare fresh:0                                    # the portfolios, prior loo
    ../.venv/bin/python champion.py multilingual                                       # 43 tasks, 8 languages

prior = loo       the backoff prior of a training reading leaves the row's own label out (sslr.loo_prior)
        constant  one prior for all rows, as in every result recorded before 2026-12-23

Families, all converged (precond_fit.py) where they have readings: jc, rc, tot, LR, lexlr
(family_dump.py), j_e5 (its --set enc2) and j_me5l_m3_tap (as in fusion_tap_family.py).
Writes results/families_champion/<prior>/<pool>/<task>_s<split>.npz, by atomic rename."""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "families_champion"
PRIORS = ("constant", "loo")
SMALL = ("jc", "rc", "LR", "lexlr", "tot", "j_e5")                # 619 + e5
FAMS = (*SMALL, "j_me5l_m3_tap")


def pool_tasks(pool):
    from fusion_tap_family import pool_tasks as tasks
    return sorted(set(tasks(pool)))


def constant_prior(ys, smooth=0.5, multilabel=False):
    """The prior of the results before 2026-12-23: the same for every row, own label included."""
    n, K = ys.shape
    return ((ys.sum(0, keepdim=True) + smooth) / (n + (2 * smooth if multilabel else smooth * K))).expand(n, K)


def fusion(w, t, task, split):
    """fit_predict of j_me5l_m3_tap for task t."""
    import torch
    import family_dump as fd
    import ideas
    import precond_fit
    from fusion_tap_family import TAP_BETA, _center_unit_fold
    from ideas_x import rel_ladder

    pre = "nl_" if t.name.startswith("nl_") else ""

    def load(key, norm):
        u = ideas.Task(f"{pre}{key}/{task}", split)
        if not all(torch.equal(getattr(u, k), getattr(t, k)) for k in ("ys", "yv", "yt")):
            raise ValueError(f"Label mismatch between {t.name} and {u.name}")
        X = torch.cat([u.xs, u.xv]), u.xt
        return tuple(torch.nn.functional.normalize(v, dim=1) for v in X) if norm else X

    X = {"me5l": load("me5l", True), "bgem3_2048": load("bgem3_2048", True), "tap": load("me5l_L16", False)}

    def rows(s, key):
        return X[key][0][s.rows], X[key][1] if s.rows_e is None else X[key][0][s.rows_e]

    def bank(s, key):
        a, b = rows(s, key)
        Dk = ideas.dist(a, a)
        taus = rel_ladder(Dk)
        return a, b, (ideas.readings_d(Dk, s.Y, taus, w.A, loo=True),
                      ideas.readings_d(ideas.dist(b, a), s.Y, taus, w.A))

    def fit_predict(name, s, grid):
        Z = s.get("lexz", lambda: fd._lex_features(s))
        C = s.get("charF", lambda: fd._lex_bank(s, "char"))
        parts = [(s.x, s.xe, s.dense())] + [s.get(("fbank", k), lambda: bank(s, k)) for k in ("me5l", "bgem3_2048")]
        tap = s.get("tap", lambda: _center_unit_fold(*rows(s, "tap")))
        xk, xe = (torch.cat([p[i] for p in parts] + [Z[i], TAP_BETA * tap[i]], 1) for i in (0, 1))
        Fk, Fe = (torch.cat([p[2][i] for p in parts] + [C[i]], 2) for i in (0, 1))
        m = precond_fit.fit(xk, s.y, Fk, grid, s.K, [(16 * i, 16 * i + 16) for i in range(len(parts) + 1)])
        if float(m.grad.max()) > 1e-4:
            print(f"  not converged: {name} {task} gradient {float(m.grad.max()):.1e}", flush=True)
        with torch.no_grad():
            return torch.log_softmax(m(xe, Fe), -1)

    return fit_predict


def device_for(pool, task):
    """One CPU core for two classes, where the GPU is no faster; the GPU for more."""
    d = HERE / "cache" / "mteb"
    with np.load((d if pool == "bge" else d / pool) / f"{task}.npz") as z:
        return "cuda" if len(np.unique(z["ytr"])) > 2 else "cpu"


def fit(item, device):
    prior, pool, split, task = item.split(":")
    if prior not in PRIORS:
        raise ValueError(f"prior must be one of {PRIORS}, got {prior}")
    path = OUT / prior / pool / f"{task}_s{split}.npz"
    if path.exists():
        return print(f"exists: {path}")
    if device == "auto":
        device = device_for(pool, task)
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.set_default_device(device)
    if device == "cuda":                                                  # leave most of the card to others
        torch.cuda.set_per_process_memory_fraction(min(1.0, 14e9 / torch.cuda.get_device_properties(0).total_memory))
    import family_dump as fd
    import ideas
    import sslr
    from ideas_x import texts
    loo = fit.__dict__.setdefault("loo_prior", sslr.loo_prior)
    sslr.loo_prior = constant_prior if prior == "constant" else loo       # read by sslr.readings, ideas.readings_d
    t0, split = time.time(), int(split)
    w = fd.register()
    t = ideas.Task(task if pool == "bge" else f"{pool}/{task}", split)
    xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
    N = len(xa)
    res = dict(K=t.K, N=N, y_test=t.yt.cpu().numpy(), names=np.array(FAMS))
    if t.K >= 2:
        res |= recorded(pool, task, split, res)
        todo = [n for n in FAMS if f"ll_{n}" not in res]
        joint, enc2, conv = fd.joint_set(w)[1], fd.enc2_set(w, t, ("e5",))[1], fd.converged_set(w)[1]
        fit_of = {"jc": joint, "rc": joint, "LR": conv, "lexlr": conv, "tot": conv, "j_e5": enc2,
                  "j_me5l_m3_tap": fusion(w, t, task, split)}
        grid = {n: w.LR_GRID if n in ("LR", "lexlr") else w.G24 for n in FAMS}
        ts, tv, tt = texts(t)
        ta = list(ts) + list(tv)
        ll, sec = dict.fromkeys(FAMS, 0.0), dict.fromkeys(FAMS, 0.0)

        def timed(n, s, g):
            t1 = time.time()
            r = fit_of[n](n, s, g)
            sec[n] += time.time() - t1
            return r

        for held in w._stratified_folds(ya.cpu().numpy(), n_folds=5, seed=13):
            keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
            s = w.Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep], xa[held], [ta[i] for i in held])
            s.rows, s.rows_e = keep, held
            for n in todo:
                ll[n] = ll[n] + timed(n, s, grid[n])[:, torch.arange(len(held)), ya[held]].sum(1)
        s = w.Split(xa, ya, t.K, ta, t.xt, list(tt))
        s.rows, s.rows_e = np.arange(N), None
        for n in todo:
            _, wg = w._family_bma_from_ll(ll[n])
            _, wa, ga = w._active_subset(wg, grid[n])
            P = torch.einsum("g,gnk->nk", wa, timed(n, s, ga).exp())
            if not torch.isfinite(P).all() or not torch.isfinite(ll[n]).all():
                raise FloatingPointError(f"non-finite in {n}")
            res |= {f"ll_{n}": ll[n].cpu().numpy(), f"P_{n}": P.cpu().numpy().astype(np.float32), f"sec_{n}": sec[n]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)
    import portfolios
    print(f"N={N} K={t.K} device={device} bits={portfolios.score(res, uniform(FAMS))[0]:.5f} seconds={time.time() - t0:.1f}")


def recorded(pool, task, split, res):
    """LR and lexlr of family_dump.py on the same rows, if stored: they have no readings, so no prior."""
    p = HERE / "results" / "families" / pool / f"{task}_s{split}.npz"
    if not p.exists():
        return {}
    with np.load(p) as z:
        if any(not np.array_equal(z[k], res[k]) for k in ("K", "N", "y_test")):
            raise ValueError(f"Different rows in {p}")
        return {f"{q}_{n}": z[f"{q}_{n}"] for n in ("LR", "lexlr") if f"ll_{n}" in z.files for q in ("ll", "P", "sec")}


def uniform(names):
    return {n: 1 / len(names) for n in names}


def report(pools):
    from added_family import family, line, paired
    from portfolios import score
    mixes = {"619": SMALL[:5], "619+e5": SMALL, "champion": FAMS}
    for pool, split in (p.split(":") for p in pools):
        R = {}
        for f in sorted((OUT / "loo" / pool).glob(f"*_s{split}.npz")):
            g = OUT / "constant" / pool / f.name
            if ".tmp" in f.name or not g.exists():
                continue
            r = R[f.name[:-len(f"_s{split}.npz")]] = {}
            for prior, p in (("loo", f), ("constant", g)):
                with np.load(p) as z:
                    d = {k: z[k] for k in z.files}
                r["K"] = int(d["K"])
                r |= {f"{prior} {m}": score(d, uniform(v))[0] for m, v in {**mixes, **{n: (n,) for n in FAMS}}.items()}
        print(f"\n== {pool}:{split}: {len(R)} of {len(pool_tasks(pool))} tasks")
        if not R:
            continue
        mean = lambda k: np.mean([r[k] for r in R.values()])
        for m in (*mixes, *(n for n in FAMS if n not in ("LR", "lexlr"))):
            line(f"  {m:14s} {mean('constant ' + m):.4f} → {mean('loo ' + m):.4f}", paired(R, f"loo {m}", f"constant {m}"))
        for name, keep in (("without Diversity", lambda t: family(t) != "legal: Diversity"),
                           ("K = 2", lambda t: R[t]["K"] == 2), ("K > 2", lambda t: R[t]["K"] > 2)):
            if any(map(keep, R)):
                line(f"    champion, {name}", paired(R, "loo champion", "constant champion", keep))


def compare(pools):
    """The portfolios against each other and against plain LR, all with the leave-one-out prior."""
    from added_family import family, line, paired
    from portfolios import score
    mixes = {"LR": ("LR",), "619": SMALL[:5], "619+e5": SMALL, "champion": FAMS}
    for pool, split in (p.split(":") for p in pools):
        R = {}
        for n in pool_tasks(pool):
            f = OUT / "loo" / pool / f"{n}_s{split}.npz"
            if f.exists():
                with np.load(f) as z:
                    d = {k: z[k] for k in z.files}
                S = {m: score(d, uniform(v)) for m, v in mixes.items()}
                R[n] = {"K": int(d["K"]), "N": int(d["N"]), **{m: v[0] for m, v in S.items()},
                        **{f"accuracy {m}": v[1] for m, v in S.items()}}
        print(f"\n== {pool}:{split}: {len(R)} of {len(pool_tasks(pool))} tasks")
        if not R:
            continue
        print("  " + "  ".join(f"{m} {np.mean([r[m] for r in R.values()]):.4f} "
                               f"({100 * np.mean([r['accuracy ' + m] for r in R.values()]):.2f} %)" for m in mixes))
        for a, b in (("619", "LR"), ("619+e5", "619"), ("champion", "619+e5"), ("champion", "LR")):
            line(f"  {a} − {b}", paired(R, a, b))
            by = {}
            for n, r in R.items():
                by.setdefault(family(n), []).append(r[a] - r[b])
            print(f"    mean over {len(by)} families {np.mean([np.mean(v) for v in by.values()]):+.4f}, "
                  f"better {sum(np.mean(v) < 0 for v in by.values())}")
        for n, r in R.items():
            print(f"    {n:32s} K={r['K']:3d} N={r['N']:4d}  " + "  ".join(f"{r[m]:.4f}" for m in mixes))


def multilingual():
    """The champion as it is (own encoder: English BGE) and with BGE-M3 as own encoder, against the
    models with BGE-M3 alone.  Plan: research/idea_notes.md, "Champion outside English"."""
    from added_family import family, line, paired
    from portfolios import score
    mixes = {"LR": ("LR",), "619": SMALL[:5], "619+e5": SMALL, "champion": FAMS}
    pools = {"en": "ml_bgeen", "m3": "ml_bgem3"}
    R, names = {}, pool_tasks("ml_bgeen")
    for n in names:
        files = {q: OUT / "loo" / p / f"{n}_s0.npz" for q, p in pools.items()}
        if not all(f.exists() for f in files.values()):
            continue
        r = R[n] = {}
        for q, f in files.items():
            with np.load(f) as z:
                d = {k: z[k] for k in z.files}
            if q == "m3" and not np.array_equal(d["y_test"], y):
                raise ValueError(f"Different rows in {f}")
            y = d["y_test"]
            r |= {"K": int(d["K"]), "N": int(d["N"])}
            for m, v in mixes.items():
                r[f"{m} {q}"], r[f"accuracy {m} {q}"] = score(d, uniform(v))[:2]
    print(f"{len(R)} of {len(names)} tasks")
    pairs = (("champion en", "619 m3"), ("champion en", "619+e5 en"), ("champion m3", "champion en"),
             ("champion m3", "619 m3"), ("619 m3", "LR m3"), ("champion en", "LR en"))
    for title, keep in (("not English", lambda t: t[-2:] != "en"), ("English", lambda t: t[-2:] == "en")):
        T = [t for t in R if keep(t)]
        if not T:
            continue
        print(f"\n== {title}: {len(T)} tasks")
        for q in pools:
            print(f"  own encoder {pools[q][3:]:6s}" + "  ".join(
                f"{m} {np.mean([R[t][f'{m} {q}'] for t in T]):.4f} "
                f"({100 * np.mean([R[t][f'accuracy {m} {q}'] for t in T]):.2f} %)" for m in mixes))
        for a, b in pairs:
            line(f"  {a} − {b}", paired(R, a, b, keep))
            by = {}
            for t in T:
                by.setdefault(family(t), []).append(R[t][a] - R[t][b])
            print(f"    mean over {len(by)} datasets {np.mean([np.mean(v) for v in by.values()]):+.4f}, "
                  f"better {sum(np.mean(v) < 0 for v in by.values())}")
    print("\n  language   LR m3   619 m3   champion en   champion m3")
    for g in sorted({t[-2:] for t in R}):
        T = [t for t in R if t[-2:] == g]
        print(f"  {g} ({len(T)})  " + "  ".join(f"{np.mean([R[t][k] for t in T]):.4f}"
                                              for k in ("LR m3", "619 m3", "champion en", "champion m3")))
    for t, r in R.items():
        print(f"    {t:40s} K={r['K']:3d} N={r['N']:4d}  " + "  ".join(
            f"{r[k]:.4f}" for k in ("LR m3", "619 m3", "champion en", "champion m3")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "items", "report", "compare", "multilingual"])
    ap.add_argument("what", nargs="*", help="fit: one item; items, report: pool:split ...")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.cmd == "fit":
        for item in a.what:
            fit(item, a.device)
    elif a.cmd == "items":
        for pool, split in (p.split(":") for p in a.what):
            for n in pool_tasks(pool):
                print(f"{pool}:{split}:{n}")
    elif a.cmd == "report":
        report(a.what)
    elif a.cmd == "compare":
        compare(a.what)
    else:
        multilingual()


if __name__ == "__main__":
    main()
