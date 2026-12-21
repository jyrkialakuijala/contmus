"""Second-moment quadratic families (j_dq, j_m2) on top of 619 + e5.
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python m2_family.py cache bge [nl_bge new]
    ../.venv/bin/python m2_family.py fit --jobs 8 [--only j_dq,j_m2] bge:0
    ../.venv/bin/python m2_family.py report bge:0 [bge:1 nl_bge:0 new:0]

Families (converged precond_fit, exact 5-fold CV splits of family_dump.py):
  j_dq  j_e5 + 0.5 * doc_quad (528-d upper triangle of z z^T on top-32 training PCA of [BGE; e5])
  j_m2  j_e5 + 0.5 * sent_m2  (528-d upper triangle of (1/m) Σ z_i z_i^T on top-32 training-sentence
        BGE PCA; falls back to BGE doc_quad on single-sentence tasks / ArXiv)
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
OUT = HERE / "results" / "families_m2"
PCA_R = 32
BETA = 0.5
NAMES = ("j_dq", "j_m2")


def pool_tasks(enc):
    own = DIR / enc / "tasks.txt"
    return own.read_text().split() if own.exists() else (DIR / "tasks.txt").read_text().split()


def task_sentences(task):
    from text_units import paragraphs, sentences
    d = json.loads((TEXTS / f"{task}.json").read_text())
    return [[s for p in paragraphs(txt) for s in sentences(p)] for txt in d["tr"] + d["te"]]


def eligible(counts):
    return np.mean(counts >= 2) >= 0.10


def sentence_source(enc, task):
    if task == "ArxivClassification.v2":
        return "document"
    if (DIR / f"{enc}_sents" / f"{task}.npz").exists():
        return "sentence"
    if eligible(np.array(list(map(len, task_sentences(task))))):
        raise FileNotFoundError(f"Missing sentence embeddings for {task}. Run m2_family.py cache {enc}")
    return "document"


def pending(path, requested, enc, task):
    if not path.exists():
        return requested
    with np.load(path) as z:
        def complete(name):
            if name not in z["names"]:
                return False
            if int(z["K"]) < 2:
                return True
            if f"P_{name}" not in z or f"ll_{name}" not in z:
                return False
            return name != "j_m2" or ("m2_source" in z and str(z["m2_source"]) == sentence_source(enc, task))
        return [n for n in requested if not complete(n)]


def save_result(path, res):
    if path.exists():
        with np.load(path) as old:
            for key in ("K", "N", "y_test"):
                if not np.array_equal(old[key], res[key]):
                    raise ValueError(f"Incompatible {key} in {path}")
            names = set(old["names"]) | set(res["names"])
            res = {**old, **res, "names": np.array([n for n in NAMES if n in names])}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)


def check_alignment(means, tr_orig, te_orig, train, test, task):
    rows = np.concatenate([tr_orig, te_orig])
    docs = np.concatenate([train, test])
    docs = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    own = (docs * means[rows]).sum(1)
    other = (docs * means[rows - 1]).sum(1)
    if (own > other).mean() < 0.9:
        raise ValueError(f"row alignment failed on {task}")


def cache_sents(pools):
    """Cache fp16 BGE sentence embeddings + per-doc sentence counts for multi-sentence tasks."""
    import torch
    from embed_units import embed_units
    from embed_windows import Encoder

    enc = Encoder("cuda")
    torch.cuda.set_per_process_memory_fraction(8e9 / torch.cuda.get_device_properties(0).total_memory)
    for pool in pools:
        out_dir = DIR / f"{pool}_sents"
        out_dir.mkdir(parents=True, exist_ok=True)
        tasks = pool_tasks(pool)
        t0, last = time.time(), 0.0
        todo = [n for n in tasks if n != "ArxivClassification.v2" and not (out_dir / f"{n}.npz").exists()]
        print(f"cache {pool}: {len(todo)} tasks", flush=True)
        for i, n in enumerate(todo):
            S = task_sentences(n)
            counts = np.array([len(q) for q in S], dtype=np.int32)
            # Only cache sentence embeddings if >= 10% of texts have >= 2 sentences
            if not eligible(counts):
                continue
            uniq = {}
            ix = [uniq.setdefault(s, len(uniq)) for q in S for s in q]
            E = embed_units(enc, list(uniq))[ix].astype(np.float16)
            tmp = out_dir / f"{n}.tmp.npz"
            np.savez_compressed(tmp, E=E, counts=counts)
            os.replace(tmp, out_dir / f"{n}.npz")
            if time.time() - last >= 30 or i + 1 == len(todo) or i < 2:
                last = time.time()
                print(f"  [{time.strftime('%T')}] {pool} {i + 1}/{len(todo)} {n}: {len(E)} sents, "
                      f"{(last - t0) / 60:.1f} min", flush=True)


def _unit_center_pair(A_tr, A_ev, dtype):
    import torch
    n_tr = np.linalg.norm(A_tr, axis=1, keepdims=True)
    n_ev = np.linalg.norm(A_ev, axis=1, keepdims=True)
    A_tr = np.where(n_tr > 1e-6, A_tr / np.maximum(n_tr, 1e-12), 0.0)
    A_ev = np.where(n_ev > 1e-6, A_ev / np.maximum(n_ev, 1e-12), 0.0)
    mu = A_tr.mean(0, keepdims=True)
    return (torch.as_tensor(A_tr - mu, dtype=dtype),
            torch.as_tensor(A_ev - mu, dtype=dtype))


def doc_quad_pair(X_tr_t, X_ev_t, r=PCA_R):
    """Fold-strict top-r PCA quadratic features z z^T (528-d upper triangle), unit-normalized and centred."""
    X_tr = X_tr_t.numpy().astype(np.float64)
    X_ev = X_ev_t.numpy().astype(np.float64)
    mu = X_tr.mean(0, keepdims=True)
    Xc_tr, Xc_ev = X_tr - mu, X_ev - mu
    C = (Xc_tr.T @ Xc_tr) / max(len(X_tr), 1)
    eig, V = np.linalg.eigh(C)
    idx = np.argsort(eig)[::-1][:r]
    Vr = V[:, idx]
    sr = np.sqrt(np.maximum(eig[idx], 1e-6))
    Z_tr = (Xc_tr @ Vr) / sr[None, :]
    Z_ev = (Xc_ev @ Vr) / sr[None, :]
    tri = np.triu_indices(r, 0)
    Q_tr = (Z_tr[:, :, None] * Z_tr[:, None, :])[:, tri[0], tri[1]]
    Q_ev = (Z_ev[:, :, None] * Z_ev[:, None, :])[:, tri[0], tri[1]]
    return _unit_center_pair(Q_tr, Q_ev, X_tr_t.dtype)


def sent_m2_pair(E_all, offsets, rows_tr, rows_ev, dtype, r=PCA_R):
    """Fold-strict top-r sentence PCA second-moment (1/m) Σ z_i z_i^T (528-d), unit-normalized and centred."""
    # Gather training sentences only for PCA
    tr_slices = [E_all[offsets[i]:offsets[i + 1]] for i in rows_tr]
    S_tr = np.concatenate(tr_slices, axis=0).astype(np.float64)
    mu = S_tr.mean(0, keepdims=True)
    S_tr -= mu
    C = (S_tr.T @ S_tr) / max(len(S_tr), 1)
    eig, V = np.linalg.eigh(C)
    idx = np.argsort(eig)[::-1][:r]
    Vr = V[:, idx]
    sr = np.sqrt(np.maximum(eig[idx], 1e-6))
    proj = Vr / sr[None, :]  # (768, r)
    tri = np.triu_indices(r, 0)
    dim = len(tri[0])

    def compute(rows):
        out = np.empty((len(rows), dim), dtype=np.float64)
        for j, i in enumerate(rows):
            seg = E_all[offsets[i]:offsets[i + 1]].astype(np.float64) - mu
            z = seg @ proj
            out[j] = ((z.T @ z) / max(len(z), 1))[tri]
        return out

    return _unit_center_pair(compute(rows_tr), compute(rows_ev), dtype)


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
        from ideas_x import rel_ladder, split_index, texts

        w = fd.register()
        t = ideas.Task(task if enc == "bge" else f"{enc}/{task}", split)
        fams = [n for n in NAMES if not only or n in only]
        path = OUT / enc / f"{task}_s{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        res = dict(K=t.K, y_test=t.yt.numpy(), names=np.array(fams))
        xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
        N = res["N"] = len(xa)
        if t.K >= 2:
            e5_prefix = "nl_e5/" if enc.startswith("nl_") else "e5/"
            u = ideas.Task(e5_prefix + task, split)
            assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
            E5 = tuple(torch.nn.functional.normalize(v, dim=1) for v in (torch.cat([u.xs, u.xv]), u.xt))

            # Optional cached sentences for j_m2
            sent_path = DIR / f"{enc}_sents" / f"{task}.npz"
            sent_data = None
            if "j_m2" in fams:
                res["m2_source"] = sentence_source(enc, task)
            if res.get("m2_source") == "sentence":
                with np.load(sent_path) as z:
                    E_all = z["E"].astype(np.float32)
                    counts = z["counts"].astype(np.int64)
                offsets = np.zeros(len(counts) + 1, dtype=np.int64)
                np.cumsum(counts, out=offsets[1:])
                a_i, b_i, c_i = split_index(t)
                tr_orig = np.concatenate([a_i, b_i])
                te_orig = c_i
                # Sanity check row alignment
                means = np.stack([E_all[offsets[i]:offsets[i + 1]].mean(0) for i in range(len(counts))])
                means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
                check_alignment(means, tr_orig, te_orig, xa.numpy(), t.xt.numpy(), task)
                sent_data = (E_all, offsets, tr_orig, te_orig)

            def second_e5(s):
                def f():
                    a = E5[0][s.rows]
                    b = E5[1] if s.rows_e is None else E5[0][s.rows_e]
                    Dk = dist(a, a)
                    taus = rel_ladder(Dk)
                    return a, b, (readings_d(Dk, s.Y, taus, w.A, loo=True),
                                  readings_d(dist(b, a), s.Y, taus, w.A))
                return s.get("e5", f)

            def fit_predict(name, s, grid):
                Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
                C = s.get("charF", lambda: fd._lex_bank(s, "char"))
                ae, be, Fe5 = second_e5(s)
                if name == "j_dq":
                    qk, qe = doc_quad_pair(torch.cat([s.x, ae], 1), torch.cat([s.xe, be], 1))
                else:  # j_m2
                    if sent_data is not None:
                        E_all, offsets, tr_orig, te_orig = sent_data
                        r_tr = tr_orig[s.rows]
                        r_ev = te_orig if s.rows_e is None else tr_orig[s.rows_e]
                        qk, qe = sent_m2_pair(E_all, offsets, r_tr, r_ev, s.x.dtype)
                    else:
                        qk, qe = doc_quad_pair(s.x, s.xe)
                xk = torch.cat([s.x, ae, Zk, BETA * qk], 1)
                xe = torch.cat([s.xe, be, Ze, BETA * qe], 1)
                Fk = torch.cat([s.dense()[0], Fe5[0], C[0]], 2)
                Fe = torch.cat([s.dense()[1], Fe5[1], C[1]], 2)
                blocks = [(0, 16), (16, 32), (32, 48)]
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
        save_result(path, res)
        return job, time.time() - t0, None
    except Exception:
        return job, time.time() - t0, traceback.format_exc()


def report(pools):
    from added_family import BASE, family, line, paired
    from portfolios import score
    for pool in pools:
        enc, sp = pool.split(":")
        R = {}
        sources = {}
        for f in sorted(glob.glob(str(OUT / enc / f"*_s{sp}.npz"))):
            if ".tmp" in f:
                continue
            t = pathlib.Path(f).name[:-len(f"_s{sp}.npz")]
            d = {}
            for q in ("families", "families_joint", "families_enc2", "families_m2"):
                p = pathlib.Path(f) if q == "families_m2" else HERE / "results" / q / enc / f"{t}_s{sp}.npz"
                if q == "families_joint" and not p.exists():
                    continue
                with np.load(p) as z:
                    d |= {k: z[k] for k in z.files if k != "names"}
                    if q == "families_m2":
                        fams = [str(n) for n in z["names"]]
                        if "j_m2" in fams and int(z["K"]) >= 2:
                            sources[t] = str(z.get("m2_source", "unknown"))
            for c, o in (("jc", "joint"), ("rc", "ricci")):
                if f"P_{c}" not in d and f"P_{o}" in d:
                    d |= {f"P_{c}": d[f"P_{o}"], f"ll_{c}": d[f"ll_{o}"]}
            mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
            r = R[t] = {"619": mix(), "619+e5": mix("j_e5"), "j_e5": score(d, {"j_e5": 1.0})[0]}
            for n in fams:
                r[n] = score(d, {n: 1.0})[0]
                r[f"rep_{n}"] = mix(n)
                r[f"add_{n}"] = mix("j_e5", n)
        no = lambda t: family(t) != "legal: Diversity"
        if not R:
            print(f"{pool}: no results")
            continue
        unknown = sum(v == "unknown" for v in sources.values())
        if unknown:
            print(f"{pool}: {unknown} legacy j_m2 results with unknown source. Refit to verify.")
        print(f"\n== {pool} ({len(R)} tasks): 619 {np.mean([r['619'] for r in R.values()]):.4f}, "
              f"619+e5 {np.mean([r['619+e5'] for r in R.values()]):.4f} ==")
        for n in NAMES:
            Q = {t: r for t, r in R.items() if n in r}
            if not Q:
                continue
            print(f"  {n} coverage {len(Q)}/{len(R)}")
            print(f"  {n}: alone {np.mean([r[n] for r in Q.values()]):.4f}  "
                  f"619+{n} {np.mean([r[f'rep_{n}'] for r in Q.values()]):.4f}  "
                  f"619+e5+{n} {np.mean([r[f'add_{n}'] for r in Q.values()]):.4f}")
            line(f"    619+e5+{n} − 619+e5", paired(Q, f"add_{n}", "619+e5"))
            line("      without Diversity", paired(Q, f"add_{n}", "619+e5", no))
            line(f"    619+{n} − 619+e5 (replace)", paired(Q, f"rep_{n}", "619+e5"))
            line("      without Diversity", paired(Q, f"rep_{n}", "619+e5", no))
            line(f"    {n} − j_e5 (alone)", paired(Q, n, "j_e5"))
            if n == "j_m2" and any(no(t) and sources.get(t) == "sentence" for t in Q):
                line("    619+e5+j_m2 (multi-sent, no Div)",
                     paired(Q, "add_j_m2", "619+e5", lambda t: no(t) and sources.get(t) == "sentence"))
        Q = {t: r for t, r in R.items() if all(n in r for n in NAMES)}
        if Q:
            line("  619+e5+j_m2 − 619+e5+j_dq", paired(Q, "add_j_m2", "add_j_dq"))
            line("    without Diversity", paired(Q, "add_j_m2", "add_j_dq", no))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "fit", "report"])
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.cmd == "cache":
        return cache_sents(a.pools)
    if a.cmd == "report":
        return report(a.pools)
    requested = a.only.split(",") if a.only else list(NAMES)
    if set(requested) - set(NAMES):
        ap.error(f"--only expects a comma-separated subset of {NAMES}")
    jobs = []
    for spec in dict.fromkeys(a.pools):
        enc, sp = spec.split(":")
        for n in pool_tasks(enc):
            if a.tasks not in n:
                continue
            path = OUT / enc / f"{n}_s{int(sp)}.npz"
            missing = pending(path, requested, enc, n)
            if missing:
                jobs.append((enc, n, int(sp), missing))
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
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
