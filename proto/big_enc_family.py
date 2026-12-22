"""Full converged families for the big encoders that cleared Experiment D:
  j_me5l / o_me5l    intfloat/multilingual-e5-large (560M, 1024-d, 512-tok)
  j_bgem3 / o_bgem3  BAAI/bge-m3 (568M, 1024-d, 2048-tok)
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python big_enc_family.py embed nl_bge new
    ../.venv/bin/python big_enc_family.py fit --jobs 8 [--only j_me5l,j_bgem3] bge:0
    ../.venv/bin/python big_enc_family.py report bge:0 [bge:1 nl_bge:0 new:0]
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import glob
import json
import multiprocessing as mp
import pathlib
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).parent
DIR = HERE / "cache" / "mteb"
TEXTS = HERE / "cache" / "mteb_texts"
OUT = HERE / "results" / "families_big"
ALL_FAMS = ("j_me5l", "o_me5l", "j_bgem3", "o_bgem3")
KEY_MAP = {"me5l": "me5l", "bgem3": "bgem3_2048"}


def pool_tasks(enc):
    own = DIR / enc / "tasks.txt"
    return own.read_text().split() if own.exists() else (DIR / "tasks.txt").read_text().split()


def embed_pools(pools):
    import torch
    from big_enc_bench import HFEncoder
    torch.cuda.set_per_process_memory_fraction(14e9 / torch.cuda.get_device_properties(0).total_memory)
    specs = [
        ("me5l", "intfloat/multilingual-e5-large", "mean", "query: ", 512),
        ("bgem3_2048", "BAAI/bge-m3", "cls", "", 2048),
    ]
    for key, repo, pooling, prefix, max_len in specs:
        needed = []
        for pool in pools:
            ref_dir = DIR / pool if pool != "bge" else DIR
            out_dir = DIR / (f"nl_{key}" if pool.startswith("nl_") else key)
            out_dir.mkdir(parents=True, exist_ok=True)
            for n in pool_tasks(pool):
                if not (out_dir / f"{n}.npz").exists():
                    needed.append((pool, ref_dir, out_dir, n))
        if not needed:
            continue
        print(f"Embedding {key} for {len(needed)} tasks...", flush=True)
        enc = HFEncoder(repo, pooling=pooling, prefix=prefix, max_len=max_len, device="cuda")
        t0 = time.time()
        for i, (pool, ref_dir, out_dir, n) in enumerate(needed):
            d = json.load(open(TEXTS / f"{n}.json"))
            ref = np.load(ref_dir / f"{n}.npz")
            x = enc.encode(d["tr"] + d["te"], budget=8192)
            h = len(d["tr"])
            tmp = out_dir / f"{n}.tmp.npz"
            np.savez_compressed(tmp, xtr=x[:h], ytr=ref["ytr"], xte=x[h:], yte=ref["yte"])
            os.replace(tmp, out_dir / f"{n}.npz")
            if (i + 1) % 10 == 0 or i + 1 == len(needed):
                print(f"  [{time.strftime('%T')}] {key} {i + 1}/{len(needed)} ({pool}/{n}) {(time.time() - t0) / 60:.1f} min", flush=True)
        del enc
        torch.cuda.empty_cache()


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
            held_out = enc.startswith("nl_")
            need_keys = sorted({f.split("_", 1)[1] for f in fams})
            X = {}
            for k in need_keys:
                ck = ("nl_" if held_out else "") + KEY_MAP[k]
                u = ideas.Task(f"{ck}/{task}", split)
                assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
                X[k] = tuple(torch.nn.functional.normalize(v, dim=1) for v in (torch.cat([u.xs, u.xv]), u.xt))

            def second(s, k):
                def f():
                    a = X[k][0][s.rows]
                    b = X[k][1] if s.rows_e is None else X[k][0][s.rows_e]
                    Dk = dist(a, a)
                    taus = rel_ladder(Dk)
                    return a, b, (readings_d(Dk, s.Y, taus, w.A, loo=True),
                                  readings_d(dist(b, a), s.Y, taus, w.A))
                return s.get(("big", k), f)

            def fit_predict(name, s, grid):
                Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
                C = s.get("charF", lambda: fd._lex_bank(s, "char"))
                kind, _, k = name.partition("_")
                parts = [] if kind == "o" else [(s.x, s.xe, s.dense())]
                parts.append(second(s, k))
                xk = torch.cat([p[0] for p in parts] + [Zk], 1)
                xe = torch.cat([p[1] for p in parts] + [Ze], 1)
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
            for q in ("families", "families_joint", "families_enc2", "families_big"):
                p = HERE / "results" / q / enc / f"{t}_s{sp}.npz"
                if q == "families_joint" and not p.exists():
                    continue
                with np.load(p) as z:
                    d |= {k: z[k] for k in z.files if k != "names"}
                    if q == "families_big":
                        fams = [str(n) for n in z["names"]]
            for c, o in (("jc", "joint"), ("rc", "ricci")):
                if f"P_{c}" not in d and f"P_{o}" in d:
                    d |= {f"P_{c}": d[f"P_{o}"], f"ll_{c}": d[f"ll_{o}"]}
            mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
            has_mp = int(d["K"]) < 2 or "P_j_mpnet" in d
            r = R[t] = {"619": mix(), "619+e5": mix("j_e5")}
            if has_mp:
                r["619+e5+mp"] = mix("j_e5", "j_mpnet")
            for n in fams:
                r[n] = score(d, {n: 1.0})[0]
                r[f"619+{n}"] = mix(n)
                r[f"619+e5+{n}"] = mix("j_e5", n)
                if has_mp:
                    r[f"619+e5+mp+{n}"] = mix("j_e5", "j_mpnet", n)
            if "j_me5l" in fams and "j_bgem3" in fams:
                r["619+e5+both"] = mix("j_e5", "j_me5l", "j_bgem3")
                if has_mp:
                    r["619+e5+mp+both"] = mix("j_e5", "j_mpnet", "j_me5l", "j_bgem3")
        all_mp = all("619+e5+mp" in r for r in R.values())
        print(f"\n== {pool} ({len(R)} tasks): 619 {np.mean([r['619'] for r in R.values()]):.4f}, "
              f"619+e5 {np.mean([r['619+e5'] for r in R.values()]):.4f}"
              + (f", 619+e5+mp {np.mean([r['619+e5+mp'] for r in R.values()]):.4f}" if all_mp else "")
              + " ==")
        for n in fams:
            print(f"  {n:8s} alone {np.mean([r[n] for r in R.values()]):.4f}  "
                  f"619+{n} {np.mean([r[f'619+{n}'] for r in R.values()]):.4f}  "
                  f"619+e5+{n} {np.mean([r[f'619+e5+{n}'] for r in R.values()]):.4f}")
        for n in [f for f in fams if f.startswith("j_")]:
            line(f"  619+e5+{n} − 619+e5", paired(R, f"619+e5+{n}", "619+e5"))
            line("    without Diversity", paired(R, f"619+e5+{n}", "619+e5", no))
            line(f"  619+{n} − 619+e5 (replace)", paired(R, f"619+{n}", "619+e5"))
            line("    without Diversity", paired(R, f"619+{n}", "619+e5", no))
            on = "o" + n[1:]
            if on in fams:
                line(f"  619+{n} − 619+{on} (pair vs solo)", paired(R, f"619+{n}", f"619+{on}"))
            if all_mp:
                line(f"  619+e5+mp+{n} − 619+e5+mp", paired(R, f"619+e5+mp+{n}", "619+e5+mp"))
                line("    without Diversity", paired(R, f"619+e5+mp+{n}", "619+e5+mp", no))
        if "619+e5+both" in next(iter(R.values())):
            print(f"  619+e5+both: {np.mean([r['619+e5+both'] for r in R.values()]):.4f}")
            line("  619+e5+both − 619+e5", paired(R, "619+e5+both", "619+e5"))
            line("    without Diversity", paired(R, "619+e5+both", "619+e5", no))
            if all_mp:
                print(f"  619+e5+mp+both: {np.mean([r['619+e5+mp+both'] for r in R.values()]):.4f}")
                line("  619+e5+mp+both − 619+e5+mp", paired(R, "619+e5+mp+both", "619+e5+mp"))
                line("    without Diversity", paired(R, "619+e5+mp+both", "619+e5+mp", no))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "fit", "report"])
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.cmd == "embed":
        return embed_pools(a.pools)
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
