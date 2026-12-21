"""Idea 713: Classify by code length (per-class order-5 interpolated byte LM, exact LOO).
Plan in research/idea_notes.md.

    ../.venv/bin/python codelen_bench.py --jobs 8 [--tasks A,B] [--report]

Saves results/families_codelen/bge/<task>_s0.npz with families:
  codelen     order-5 interpolated byte LM per class (calibrated grid over α, length scaling, ridge)
  codelen_o0  control: order-0 byte unigram LM per class (no sequential context)
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import ctypes
import glob
import multiprocessing as mp
import pathlib
import subprocess
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "families_codelen" / "bge"
SO = HERE / "codelen_core.so"
MAX_BYTES = 16384
ALPHAS = (0.5, 2.0)
GAMMAS = (0.0, 0.5, 1.0)
REGS = (1e-4, 1e-2, 1.0)
NAMES = ("codelen", "codelen_o0")


def ensure_so():
    cpp = HERE / "codelen_core.cpp"
    if not SO.exists() or SO.stat().st_mtime < cpp.stat().st_mtime:
        subprocess.check_call(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(cpp), "-o", str(SO)])


def _load_lib():
    lib = ctypes.CDLL(str(SO))
    lib.codelen_fit_score.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.codelen_fit_score.restype = None
    return lib


def pack_bytes(tr_txt, ev_txt):
    chunks = [s.encode("utf-8", errors="ignore")[:MAX_BYTES] for s in tr_txt] + \
             [s.encode("utf-8", errors="ignore")[:MAX_BYTES] for s in ev_txt]
    lens = np.array([len(c) for c in chunks], dtype=np.int64)
    offsets = np.zeros(len(chunks) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    buf = b"".join(chunks)
    return buf, offsets, lens


def fit_calibrate_predict(L_tr, L_ev, lens_tr, lens_ev, y_tr, K):
    """Given L_tr (n_alpha, n_tr, K) and L_ev (n_alpha, n_ev, K) in bits, fit calibrated
    logit_k = b_k - beta * (L_k / max(len, 1)^gamma) for every (alpha, gamma, reg) in grid.
    Returns log_probs (G, n_ev, K)."""
    from scipy.optimize import minimize

    n_tr, n_ev = len(y_tr), L_ev.shape[1]
    l_tr = np.maximum(lens_tr, 1).astype(np.float64)
    l_ev = np.maximum(lens_ev, 1).astype(np.float64)
    out = []
    for a_i in range(len(ALPHAS)):
        for gamma in GAMMAS:
            S_tr = -L_tr[a_i] / (l_tr[:, None] ** gamma)
            S_ev = -L_ev[a_i] / (l_ev[:, None] ** gamma)
            # Center per-row (invariant in softmax) and scale by training std for well-conditioned L-BFGS
            S_tr = S_tr - S_tr.mean(1, keepdims=True)
            S_ev = S_ev - S_ev.mean(1, keepdims=True)
            sc = max(float(S_tr.std()), 1e-6)
            S_tr /= sc
            S_ev /= sc
            for reg in REGS:
                def obj_grad(theta):
                    beta = theta[0]
                    b = theta[1:]
                    Z = beta * S_tr + b[None, :]
                    Zm = Z - Z.max(1, keepdims=True)
                    E = np.exp(Zm)
                    P = E / E.sum(1, keepdims=True)
                    lse = Z.max(1) + np.log(E.sum(1))
                    nll = (lse - Z[np.arange(n_tr), y_tr]).mean()
                    loss = nll + 0.5 * reg * (beta * beta + float((b * b).sum()))
                    diff = P.copy()
                    diff[np.arange(n_tr), y_tr] -= 1.0
                    diff /= n_tr
                    gb = float((diff * S_tr).sum()) + reg * beta
                    g_bias = diff.sum(0) + reg * b
                    return loss, np.concatenate([[gb], g_bias])

                res = minimize(obj_grad, np.zeros(K + 1), jac=True, method="L-BFGS-B",
                               bounds=[(0.0, None)] + [(None, None)] * K)
                beta, b = res.x[0], res.x[1:]
                Z = beta * S_ev + b[None, :]
                Zm = Z - Z.max(1, keepdims=True)
                lse = Z.max(1) + np.log(np.exp(Zm).sum(1))
                out.append(Z - lse[:, None])
    return np.stack(out, axis=0)  # (G, n_ev, K)


def run(task):
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(1)
        import family_dump as fd
        import ideas
        from ideas_x import texts

        lib = _load_lib()
        w = fd.register()
        t = ideas.Task(task, 0)
        path = OUT / f"{task}_s0.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        res = dict(K=t.K, y_test=t.yt.numpy(), names=np.array(list(NAMES)))
        ya = torch.cat([t.ys, t.yv]).numpy().astype(np.int32)
        N = res["N"] = len(ya)
        if t.K >= 2:
            ts, tv, tt = texts(t)
            ta, te = list(ts) + list(tv), list(tt)
            G = len(ALPHAS) * len(GAMMAS) * len(REGS)
            alphas_c = (ctypes.c_double * len(ALPHAS))(*ALPHAS)

            def score_split(tr_txt, ev_txt, y_tr, max_order):
                buf, offsets, lens = pack_bytes(tr_txt, ev_txt)
                n_tr, n_ev = len(tr_txt), len(ev_txt)
                out_tr = np.empty((len(ALPHAS), n_tr, t.K), dtype=np.float64)
                out_ev = np.empty((len(ALPHAS), n_ev, t.K), dtype=np.float64)
                y_c = np.ascontiguousarray(y_tr, dtype=np.int32)
                lib.codelen_fit_score(
                    buf, offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    n_tr, n_ev, y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    t.K, max_order, alphas_c, len(ALPHAS),
                    out_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_ev.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                return fit_calibrate_predict(out_tr, out_ev, lens[:n_tr], lens[n_tr:], y_tr, t.K)

            folds = list(w._stratified_folds(ya, n_folds=5, seed=13))
            for fam, max_order in (("codelen", 5), ("codelen_o0", 0)):
                t1 = time.time()
                ll = np.zeros(G, dtype=np.float64)
                for held in folds:
                    keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
                    lp = score_split([ta[i] for i in keep], [ta[i] for i in held], ya[keep], max_order)
                    ll += lp[:, np.arange(len(held)), ya[held]].sum(1)
                lp_te = score_split(ta, te, ya, max_order)
                # Within-family BMA (exact same as family_dump.py)
                m = ll.max()
                wg = np.exp(ll - m)
                wg /= wg.sum()
                P = np.einsum("g,gnk->nk", wg, np.exp(lp_te))
                res[f"ll_{fam}"] = ll
                res[f"P_{fam}"] = P.astype(np.float32)
                res[f"sec_{fam}"] = time.time() - t1

        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **res)
        os.replace(tmp, path)
        return task, time.time() - t0, None
    except Exception:
        return task, time.time() - t0, traceback.format_exc()


def report():
    from added_family import BASE, family, line, paired
    from portfolios import score
    R = {}
    for f in sorted(glob.glob(str(OUT / "*_s0.npz"))):
        if ".tmp" in f:
            continue
        t = pathlib.Path(f).name[:-len("_s0.npz")]
        d = {}
        for q in ("families", "families_joint", "families_enc2", "families_codelen"):
            with np.load(HERE / "results" / q / "bge" / f"{t}_s0.npz") as z:
                d |= {k: z[k] for k in z.files if k != "names"}
        mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
        R[t] = {
            "lexlr": score(d, {"lexlr": 1.0})[0],
            "codelen": score(d, {"codelen": 1.0})[0],
            "codelen_o0": score(d, {"codelen_o0": 1.0})[0],
            "619c+e5": mix("j_e5"),
            "619c+e5+cl": mix("j_e5", "codelen"),
            "619c+e5+o0": mix("j_e5", "codelen_o0"),
        }
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n713 Classify by code length ({len(R)} tasks, BGE split 0): "
          + ", ".join(f"{k} {np.mean([r[k] for r in R.values()]):.4f}"
                      for k in ("lexlr", "codelen", "codelen_o0", "619c+e5", "619c+e5+cl", "619c+e5+o0")))
    for a, b in (("codelen", "codelen_o0"), ("codelen", "lexlr"),
                 ("619c+e5+cl", "619c+e5"), ("619c+e5+o0", "619c+e5"), ("619c+e5+cl", "619c+e5+o0")):
        line(f"  {a} − {b}", paired(R, a, b))
        line("    without Diversity", paired(R, a, b, no))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    ensure_so()
    names = (HERE / "cache/mteb/tasks.txt").read_text().split()
    todo = [n for n in names if a.tasks in n and not (OUT / f"{n}_s0.npz").exists()]
    print(f"{len(todo)} jobs, {a.jobs} processes", flush=True)
    done, fail, t0, last = 0, 0, time.time(), time.time()
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
        it = pool.imap_unordered(run, todo)
        while done < len(todo):
            try:
                job, sec, err = it.next(timeout=max(1.0, 60 - (time.time() - last)))
                done += 1
                if err:
                    fail += 1
                    print(f"FAILED {job}\n{err}", flush=True)
            except mp.TimeoutError:
                pass
            if time.time() - last >= 30 or done == len(todo):
                last = time.time()
                el = last - t0
                eta = f"{el / done * (len(todo) - done) / 60:.1f} min" if done else "?"
                print(f"[{time.strftime('%T')}] {done}/{len(todo)} failed {fail} elapsed {el / 60:.1f} min left {eta}", flush=True)
    report()


if __name__ == "__main__":
    main()
