"""Full converged families using BGE-M3's learned contextual sparse lexical head (sparse_linear.pt,
2048 tokens, zero extra forward pass beyond bgem3_2048).
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python bgem3_sparse_family.py cache bge nl_bge new
    ../.venv/bin/python bgem3_sparse_family.py fit --jobs 8 [--only splex,j_m3_sp] bge:0
    ../.venv/bin/python bgem3_sparse_family.py report bge:0 [bge:1 nl_bge:0 new:0]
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
import scipy.sparse as sp

HERE = pathlib.Path(__file__).parent
DIR = HERE / "cache" / "mteb"
TEXTS = HERE / "cache" / "mteb_texts"
OUT = HERE / "results" / "families_m3sp"
ALL_FAMS = ("splex", "j_m3_sp")
SP_BETA = 0.5


def pool_tasks(enc):
    own = DIR / enc / "tasks.txt"
    return own.read_text().split() if own.exists() else (DIR / "tasks.txt").read_text().split()


def cache_sparse(pools):
    """Cache BGE-M3 sparse CSR matrices (in tr + te order of cache/mteb_texts/<task>.json)."""
    import torch
    from bgem3_sparse_bench import BGEM3SparseExtractor
    torch.cuda.set_per_process_memory_fraction(14e9 / torch.cuda.get_device_properties(0).total_memory)
    needed = []
    for pool in pools:
        out_dir = DIR / (f"nl_bgem3_sparse" if pool.startswith("nl_") else "bgem3_sparse")
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in pool_tasks(pool):
            if not (out_dir / f"{n}.npz").exists():
                needed.append((pool, out_dir, n))
    if not needed:
        return
    print(f"Caching bgem3_sparse CSR for {len(needed)} tasks...", flush=True)
    ext = BGEM3SparseExtractor("cuda")
    t0 = time.time()
    for i, (pool, out_dir, n) in enumerate(needed):
        d = json.load(open(TEXTS / f"{n}.json"))
        S = ext.extract_csr(d["tr"] + d["te"])
        tmp = out_dir / f"{n}.tmp.npz"
        np.savez_compressed(tmp, data=S.data, indices=S.indices, indptr=S.indptr, shape=np.array(S.shape))
        os.replace(tmp, out_dir / f"{n}.npz")
        if (i + 1) % 20 == 0 or i + 1 == len(needed):
            print(f"  [{time.strftime('%T')}] {i + 1}/{len(needed)} ({pool}/{n}) {(time.time() - t0) / 60:.1f} min", flush=True)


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
        from ideas_x import cos_d_from_sim, rel_ladder, split_index, texts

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
            # Load cached CSR in original tr + te order and permute to (xa, xt) order via split_index
            with np.load(DIR / f"{pre}bgem3_sparse" / f"{task}.npz") as z:
                S_all = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
            a_i, b_i, c_i = split_index(t)
            S_tr_all = S_all[np.concatenate([a_i, b_i])]
            S_te_all = S_all[c_i]

            u = ideas.Task(f"{pre}bgem3_2048/{task}", split)
            assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
            X_m3 = tuple(torch.nn.functional.normalize(v, dim=1) for v in (torch.cat([u.xs, u.xv]), u.xt))

            def sp_features_and_bank(s):
                def f():
                    Sk = S_tr_all[s.rows]
                    Se = S_te_all if s.rows_e is None else S_tr_all[s.rows_e]
                    Gk = (Sk @ Sk.T).toarray().astype(np.float64)
                    Ge = (Se @ Sk.T).toarray().astype(np.float64)
                    ev, V = np.linalg.eigh(Gk)
                    keep = ev > 1e-8 * max(float(ev[-1]), 1e-12)
                    R = V[:, keep] / np.sqrt(ev[keep])
                    Zk = torch.as_tensor(Gk @ R, dtype=s.x.dtype)
                    Ze = torch.as_tensor(Ge @ R, dtype=s.x.dtype)
                    Dk, De = cos_d_from_sim(torch.as_tensor(Gk)), cos_d_from_sim(torch.as_tensor(Ge))
                    taus = rel_ladder(Dk)
                    Fsp = (readings_d(Dk, s.Y, taus, 0.003, loo=True), readings_d(De, s.Y, taus, 0.003))
                    return Zk, Ze, Fsp
                return s.get("m3_sp", f)

            def m3_bank(s):
                def f():
                    a = X_m3[0][s.rows]
                    b = X_m3[1] if s.rows_e is None else X_m3[0][s.rows_e]
                    Dk = dist(a, a)
                    taus = rel_ladder(Dk)
                    return a, b, (readings_d(Dk, s.Y, taus, w.A, loo=True),
                                  readings_d(dist(b, a), s.Y, taus, w.A))
                return s.get("m3_dense", f)

            def fit_predict(name, s, grid):
                Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
                C = s.get("charF", lambda: fd._lex_bank(s, "char"))
                Szk, Sze, Fsp = sp_features_and_bank(s)
                if name == "splex":
                    xk = torch.cat([Szk, Zk], 1)
                    xe = torch.cat([Sze, Ze], 1)
                    Fk = torch.cat([Fsp[0], C[0]], 2)
                    Fe = torch.cat([Fsp[1], C[1]], 2)
                    blocks = [(0, 16), (16, 32)]
                else:  # j_m3_sp
                    am, bm, Fm3 = m3_bank(s)
                    xk = torch.cat([s.x, am, Zk, SP_BETA * Szk], 1)
                    xe = torch.cat([s.xe, bm, Ze, SP_BETA * Sze], 1)
                    Fk = torch.cat([s.dense()[0], Fm3[0], Fsp[0], C[0]], 2)
                    Fe = torch.cat([s.dense()[1], Fm3[1], Fsp[1], C[1]], 2)
                    blocks = [(0, 16), (16, 32), (32, 48), (48, 64)]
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
            for q in ("families", "families_joint", "families_enc2", "families_big", "families_m3sp"):
                p = HERE / "results" / q / enc / f"{t}_s{sp}.npz"
                if q == "families_joint" and not p.exists():
                    continue
                with np.load(p) as z:
                    d |= {k: z[k] for k in z.files if k != "names"}
                    if q == "families_m3sp":
                        fams = [str(n) for n in z["names"]]
            for c, o in (("jc", "joint"), ("rc", "ricci")):
                if f"P_{c}" not in d and f"P_{o}" in d:
                    d |= {f"P_{c}": d[f"P_{o}"], f"ll_{c}": d[f"ll_{o}"]}
            mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
            has_mp = int(d["K"]) < 2 or "P_j_mpnet" in d
            r = R[t] = {
                "lexlr": score(d, {"lexlr": 1.0})[0],
                "j_bgem3": score(d, {"j_bgem3": 1.0})[0],
                "619+e5": mix("j_e5"),
                "619+e5+m3": mix("j_e5", "j_bgem3"),
                "619+e5+both": mix("j_e5", "j_me5l", "j_bgem3"),
            }
            if has_mp:
                r["619+e5+mp+both"] = mix("j_e5", "j_mpnet", "j_me5l", "j_bgem3")
            for n in fams:
                r[n] = score(d, {n: 1.0})[0]
                r[f"add_{n}"] = mix("j_e5", "j_me5l", "j_bgem3", n)
            if "j_m3_sp" in fams:
                r["rep_m3sp"] = mix("j_e5", "j_me5l", "j_m3_sp")
                r["619+e5+m3sp"] = mix("j_e5", "j_m3_sp")
                if has_mp:
                    r["mp_rep_m3sp"] = mix("j_e5", "j_mpnet", "j_me5l", "j_m3_sp")
                    r["mp_add_m3sp"] = mix("j_e5", "j_mpnet", "j_me5l", "j_bgem3", "j_m3_sp")
            if "splex" in fams and "j_m3_sp" in fams:
                r["rep_both"] = mix("j_e5", "j_me5l", "j_m3_sp", "splex")
        all_mp = all("619+e5+mp+both" in r for r in R.values())
        print(f"\n== {pool} ({len(R)} tasks): lexlr {np.mean([r['lexlr'] for r in R.values()]):.4f}, "
              f"j_bgem3 {np.mean([r['j_bgem3'] for r in R.values()]):.4f}, "
              f"+both {np.mean([r['619+e5+both'] for r in R.values()]):.4f} ==")
        for n in fams:
            print(f"  {n:10s} alone {np.mean([r[n] for r in R.values()]):.4f}")
        if "splex" in fams:
            line("  splex − lexlr (standalone)", paired(R, "splex", "lexlr"))
            line("    without Diversity", paired(R, "splex", "lexlr", no))
            line("  +both+splex − +both", paired(R, "add_splex", "619+e5+both"))
            line("    without Diversity", paired(R, "add_splex", "619+e5+both", no))
        if "j_m3_sp" in fams:
            line("  j_m3_sp − j_bgem3 (standalone)", paired(R, "j_m3_sp", "j_bgem3"))
            line("    without Diversity", paired(R, "j_m3_sp", "j_bgem3", no))
            line("  619+e5+m3sp − 619+e5+m3", paired(R, "619+e5+m3sp", "619+e5+m3"))
            line("    without Diversity", paired(R, "619+e5+m3sp", "619+e5+m3", no))
            line("  +me5l+m3sp − +both (replace)", paired(R, "rep_m3sp", "619+e5+both"))
            line("    without Diversity", paired(R, "rep_m3sp", "619+e5+both", no))
            line("  +both+m3sp − +both (add)", paired(R, "add_j_m3_sp", "619+e5+both"))
            line("    without Diversity", paired(R, "add_j_m3_sp", "619+e5+both", no))
            if all_mp:
                line("  +mp+me5l+m3sp − +mp+both", paired(R, "mp_rep_m3sp", "619+e5+mp+both"))
                line("    without Diversity", paired(R, "mp_rep_m3sp", "619+e5+mp+both", no))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "fit", "report"])
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.cmd == "cache":
        return cache_sparse(a.pools)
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
