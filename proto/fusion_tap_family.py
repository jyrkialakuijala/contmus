"""Joint big-encoder fusion (j_me5l_m3) and zero-extra-pass me5l_L16 tap (j_me5l_tap, j_me5l_m3_tap).
Plan in research/idea_notes.md.

    ../.venv/bin/python fusion_tap_family.py fit --jobs 8 [--only ...] bge:0
    ../.venv/bin/python fusion_tap_family.py report bge:0 [bge:1 nl_bge:0 new:0]
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import glob
import multiprocessing as mp
import pathlib
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).parent
DIR = HERE / "cache" / "mteb"
OUT = HERE / "results" / "families_fusion"
ALL_FAMS = ("j_me5l_tap", "j_me5l_m3", "j_me5l_m3_tap")
TAP_BETA = 0.5


def pool_tasks(enc):
    own = DIR / enc / "tasks.txt"
    return own.read_text().split() if own.exists() else (DIR / "tasks.txt").read_text().split()


def _center_unit_fold(tr_raw, ev_raw):
    import torch
    mu = tr_raw.mean(0, keepdim=True)
    tc, ec = tr_raw - mu, ev_raw - mu
    tn = tc / tc.norm(dim=1, keepdim=True).clamp(min=1e-12)
    en = ec / ec.norm(dim=1, keepdim=True).clamp(min=1e-12)
    m2 = tn.mean(0, keepdim=True)
    return tn - m2, en - m2


def run(job):
    enc, task, split, only = job
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        import family_dump as fd
        import ideas
        import precond_fit
        import sslr  # noqa: F401
        from ideas import dist, readings_d
        from ideas_x import rel_ladder, texts

        w = fd.register()
        t = ideas.Task(task if enc == "bge" else f"{enc}/{task}", split)
        fams = [n for n in ALL_FAMS if not only or n in only]
        path = OUT / enc / f"{task}_s{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        res = dict(K=t.K, y_test=t.yt.numpy(), names=np.array(fams))
        xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
        N = res["N"] = len(xa)
        if t.K >= 2:
            pre = "nl_" if enc.startswith("nl_") else ""

            def load_pair(key, norm=True):
                u = ideas.Task(f"{pre}{key}/{task}", split)
                assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
                a, b = torch.cat([u.xs, u.xv]), u.xt
                if norm:
                    a = torch.nn.functional.normalize(a, dim=1)
                    b = torch.nn.functional.normalize(b, dim=1)
                return a, b

            X_me5l = load_pair("me5l", norm=True)
            X_m3 = load_pair("bgem3_2048", norm=True) if any("m3" in n for n in fams) else None
            X_l16 = load_pair("me5l_L16", norm=False) if any("tap" in n for n in fams) else None

            def enc_bank(s, key, pair):
                def f():
                    a = pair[0][s.rows]
                    b = pair[1] if s.rows_e is None else pair[0][s.rows_e]
                    Dk = dist(a, a)
                    taus = rel_ladder(Dk)
                    return a, b, (readings_d(Dk, s.Y, taus, w.A, loo=True),
                                  readings_d(dist(b, a), s.Y, taus, w.A))
                return s.get(("fbank", key), f)

            def tap_pair(s):
                def f():
                    a = X_l16[0][s.rows]
                    b = X_l16[1] if s.rows_e is None else X_l16[0][s.rows_e]
                    return _center_unit_fold(a, b)
                return s.get("me5l_l16_fold", f)

            def fit_predict(name, s, grid):
                Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
                C = s.get("charF", lambda: fd._lex_bank(s, "char"))
                parts = [(s.x, s.xe, s.dense()), enc_bank(s, "me5l", X_me5l)]
                if "m3" in name:
                    parts.append(enc_bank(s, "m3", X_m3))
                x_tr = [p[0] for p in parts] + [Zk]
                x_ev = [p[1] for p in parts] + [Ze]
                if "tap" in name:
                    tk, te = tap_pair(s)
                    x_tr.append(TAP_BETA * tk)
                    x_ev.append(TAP_BETA * te)
                xk = torch.cat(x_tr, 1)
                xe = torch.cat(x_ev, 1)
                Fk = torch.cat([p[2][0] for p in parts] + [C[0]], 2)
                Fe = torch.cat([p[2][1] for p in parts] + [C[1]], 2)
                blocks = [(16 * i, 16 * i + 16) for i in range(len(parts) + 1)]
                m = precond_fit.fit(xk, s.y, Fk, grid, s.K, blocks)
                if float(m.grad.max()) > 1e-4:
                    print(f"  not converged: {name} {task} grad {float(m.grad.max()):.1e}", flush=True)
                with torch.no_grad():
                    return torch.log_softmax(m(xe, Fe), -1)

            ts, tv, tt = texts(t)
            ta = list(ts) + list(tv)
            ll = {n: 0.0 for n in fams}
            sec = dict.fromkeys(fams, 0.0)
            for held in w._stratified_folds(ya.numpy(), n_folds=5, seed=13):
                keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
                s = w.Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep],
                            xa[held], [ta[i] for i in held])
                s.rows, s.rows_e = keep, held
                for n in fams:
                    t1 = time.time()
                    ll[n] = ll[n] + fit_predict(n, s, w.G24)[:, torch.arange(len(held)), ya[held]].sum(1)
                    sec[n] += time.time() - t1
            s = w.Split(xa, ya, t.K, ta, t.xt, list(tt))
            s.rows, s.rows_e = np.arange(N), None
            for n in fams:
                t1 = time.time()
                _, wg = w._family_bma_from_ll(ll[n])
                _, wa, ga = w._active_subset(wg, w.G24)
                P = torch.einsum("g,gnk->nk", wa, fit_predict(n, s, ga).exp())
                if not torch.isfinite(P).all() or not torch.isfinite(ll[n]).all():
                    raise FloatingPointError(f"non-finite in {n}")
                res[f"ll_{n}"], res[f"P_{n}"] = ll[n].numpy(), P.numpy().astype(np.float32)
                res[f"sec_{n}"] = sec[n] + time.time() - t1
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **res)
        os.replace(tmp, path)
        return job, time.time() - t0, None
    except Exception:
        return job, time.time() - t0, traceback.format_exc()


def report(pools):
    from added_family import BASE, family, line, paired
    from portfolios import score
    no = lambda t: family(t) != "legal: Diversity"
    for pool in pools:
        enc, sp = pool.split(":")
        R = {}
        fams = None
        for f in sorted(glob.glob(str(OUT / enc / f"*_s{sp}.npz"))):
            if ".tmp" in f:
                continue
            t = pathlib.Path(f).name[:-len(f"_s{sp}.npz")]
            d = {}
            for q in ("families", "families_joint", "families_enc2", "families_big", "families_fusion"):
                p = HERE / "results" / q / enc / f"{t}_s{sp}.npz"
                if q == "families_joint" and not p.exists():
                    continue
                with np.load(p) as z:
                    d |= {k: z[k] for k in z.files if k != "names"}
                    if q == "families_fusion":
                        fams = [str(n) for n in z["names"]]
            for c, o in (("jc", "joint"), ("rc", "ricci")):
                if f"P_{c}" not in d and f"P_{o}" in d:
                    d |= {f"P_{c}": d[f"P_{o}"], f"ll_{c}": d[f"ll_{o}"]}
            mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
            has_mp = int(d["K"]) < 2 or "P_j_mpnet" in d
            r = R[t] = {
                "619+e5": mix("j_e5"),
                "619+e5+me5l": mix("j_e5", "j_me5l"),
                "619+e5+both": mix("j_e5", "j_me5l", "j_bgem3"),
                "j_me5l": score(d, {"j_me5l": 1.0})[0],
            }
            if has_mp:
                r["619+e5+mp+both"] = mix("j_e5", "j_mpnet", "j_me5l", "j_bgem3")
            for n in fams:
                r[n] = score(d, {n: 1.0})[0]
                r[f"619+e5+{n}"] = mix("j_e5", n)
                r[f"619+e5+both+{n}"] = mix("j_e5", "j_me5l", "j_bgem3", n)
                if has_mp:
                    r[f"619+e5+mp+both+{n}"] = mix("j_e5", "j_mpnet", "j_me5l", "j_bgem3", n)
            if "j_me5l_tap" in fams:
                r["619+e5+tap+m3"] = mix("j_e5", "j_me5l_tap", "j_bgem3")
        all_mp = all("619+e5+mp+both" in r for r in R.values())
        print(f"\n== {pool} ({len(R)} tasks): 619+e5 {np.mean([r['619+e5'] for r in R.values()]):.4f}, "
              f"+me5l {np.mean([r['619+e5+me5l'] for r in R.values()]):.4f}, "
              f"+both {np.mean([r['619+e5+both'] for r in R.values()]):.4f}"
              + (f", +mp+both {np.mean([r['619+e5+mp+both'] for r in R.values()]):.4f}" if all_mp else "")
              + " ==")
        for n in fams:
            print(f"  {n:15s} alone {np.mean([r[n] for r in R.values()]):.4f}  "
                  f"619+e5+{n} {np.mean([r[f'619+e5+{n}'] for r in R.values()]):.4f}  "
                  f"+both+{n} {np.mean([r[f'619+e5+both+{n}'] for r in R.values()]):.4f}")
        if "j_me5l_tap" in fams:
            line("  j_me5l_tap − j_me5l (alone)", paired(R, "j_me5l_tap", "j_me5l"))
            line("    without Diversity", paired(R, "j_me5l_tap", "j_me5l", no))
            line("  619+e5+tap − 619+e5+me5l", paired(R, "619+e5+j_me5l_tap", "619+e5+me5l"))
            line("    without Diversity", paired(R, "619+e5+j_me5l_tap", "619+e5+me5l", no))
        for n in [f for f in fams if "m3" in f]:
            line(f"  619+e5+{n} − 619+e5+both", paired(R, f"619+e5+{n}", "619+e5+both"))
            line("    without Diversity", paired(R, f"619+e5+{n}", "619+e5+both", no))
            line(f"  619+e5+both+{n} − 619+e5+both", paired(R, f"619+e5+both+{n}", "619+e5+both"))
            line("    without Diversity", paired(R, f"619+e5+both+{n}", "619+e5+both", no))
            if all_mp:
                line(f"  +mp+both+{n} − +mp+both", paired(R, f"619+e5+mp+both+{n}", "619+e5+mp+both"))
                line("    without Diversity", paired(R, f"619+e5+mp+both+{n}", "619+e5+mp+both", no))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "report"])
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.cmd == "report":
        return report(a.pools)
    only = a.only.split(",") if a.only else None
    jobs = [(enc, n, int(sp), only) for enc, sp in (p.split(":") for p in a.pools)
            for n in pool_tasks(enc)
            if a.tasks in n and not (OUT / enc / f"{n}_s{sp}.npz").exists()]
    print(f"{len(jobs)} jobs, {a.jobs} processes", flush=True)
    done, fail, t0, last = 0, 0, time.time(), time.time()
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
        it = pool.imap_unordered(run, jobs)
        while done < len(jobs):
            try:
                job, sec, err = it.next(timeout=max(1.0, 60 - (time.time() - last)))
                done += 1
                if err:
                    fail += 1
                    print(f"FAILED {job}\n{err}", flush=True)
            except mp.TimeoutError:
                pass
            if time.time() - last >= 60 or done == len(jobs):
                last = time.time()
                el = last - t0
                eta = f"{el / done * (len(jobs) - done) / 60:.1f} min" if done else "?"
                print(f"[{time.strftime('%T')}] {done}/{len(jobs)} failed {fail} elapsed {el / 60:.1f} min left {eta}", flush=True)
    report(a.pools)


if __name__ == "__main__":
    main()
