"""Idea 719: Encoder innovation (residual of e5 orthogonal to BGE).
Plan in research/idea_notes.md.

    ../.venv/bin/python innov_bench.py --jobs 8 [--tasks A,B] [--report]

Fits four variants of j_e5 on BGE split 0 (using the exact CV folds of family_dump.py):
  j_e5_r    replace the e5 reading bank with the innovation residual r_e5 bank
  j_e5_br   add the r_e5 reading bank as a fourth bank alongside BGE, e5, char
  j_e5_lin  use r_e5 in both linear features [BGE; r_e5; TF-IDF] and banks (BGE, e5, r_e5, char)
  j_e5_w    control: ZCA-whitened e5 as a fourth bank (no reference to BGE)

Saves to results/families_innov/bge/<task>_s0.npz.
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
OUT = HERE / "results" / "families_innov" / "bge"
NAMES = ("j_e5_r", "j_e5_br", "j_e5_lin", "j_e5_w")


def _innovation_pair(xb, xe_b, xa_e, xe_e):
    """Return (r_tr, r_te, w_tr, w_te): unit-normalized e5 innovation orthogonal to BGE
    (exact LOO ridge γ chosen unsupervised on training rows) and ZCA-whitened e5 control."""
    import torch
    mb, me = xb.mean(0, keepdim=True), xa_e.mean(0, keepdim=True)
    Xb, Xeb = xb - mb, xe_b - mb
    Ee, Eee = xa_e - me, xe_e - me
    # SVD of centred training BGE
    U, S, Vh = torch.linalg.svd(Xb, full_matrices=False)
    s2 = S * S
    scale = float(s2.mean().clamp(min=1e-12))
    UtE = U.T @ Ee
    best_g, best_err = scale, float("inf")
    for mult in np.logspace(-3, 2, 11):
        g = float(mult) * scale
        w = s2 / (s2 + g)
        h = (U * U) @ w
        pred = (U * w) @ UtE
        denom = (1.0 - h).clamp(min=1e-4)[:, None]
        err = float((((Ee - pred) / denom) ** 2).mean())
        if err < best_err:
            best_err, best_g = err, g
    # Ridge map A = V @ diag(S / (S^2 + g)) @ U^T E
    A = Vh.T @ ((S / (s2 + best_g))[:, None] * UtE)
    r_tr = torch.nn.functional.normalize(Ee - Xb @ A, dim=1)
    r_te = torch.nn.functional.normalize(Eee - Xeb @ A, dim=1)

    # Control: ZCA-whitened e5 with matched relative shrinkage
    rel = best_g / scale
    Ue, Se, Vhe = torch.linalg.svd(Ee, full_matrices=False)
    se2 = Se * Se
    gw = rel * float(se2.mean().clamp(min=1e-12))
    inv_root = 1.0 / torch.sqrt(se2 + gw)
    W_zca = Vhe.T @ (inv_root[:, None] * Vhe)
    w_tr = torch.nn.functional.normalize(Ee @ W_zca, dim=1)
    w_te = torch.nn.functional.normalize(Eee @ W_zca, dim=1)
    return r_tr, r_te, w_tr, w_te


def run(task):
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
        t = ideas.Task(task, 0)
        path = OUT / f"{task}_s0.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        res = dict(K=t.K, y_test=t.yt.numpy(), names=np.array(list(NAMES)))
        xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
        N = res["N"] = len(xa)
        if t.K >= 2:
            u = ideas.Task(f"e5/{task}", 0)
            assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
            E5 = tuple(torch.nn.functional.normalize(v, dim=1) for v in (torch.cat([u.xs, u.xv]), u.xt))

            def banks_of(s):
                def f():
                    a_e = E5[0][s.rows]
                    b_e = E5[1] if s.rows_e is None else E5[0][s.rows_e]
                    r_tr, r_te, w_tr, w_te = _innovation_pair(s.x, s.xe, a_e, b_e)
                    out = {"e5": (a_e, b_e), "r": (r_tr, r_te), "w": (w_tr, w_te)}
                    for k, (a, b) in list(out.items()):
                        Dk = dist(a, a)
                        taus = rel_ladder(Dk)
                        out[k + "_F"] = (readings_d(Dk, s.Y, taus, w.A, loo=True),
                                         readings_d(dist(b, a), s.Y, taus, w.A))
                    return out
                return s.get("innov", f)

            def fit_predict(name, s, grid):
                Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
                C = s.get("charF", lambda: fd._lex_bank(s, "char"))
                B = banks_of(s)
                if name == "j_e5_r":
                    xk = torch.cat([s.x, B["e5"][0], Zk], 1)
                    xe = torch.cat([s.xe, B["e5"][1], Ze], 1)
                    Fk = torch.cat([s.dense()[0], B["r_F"][0], C[0]], 2)
                    Fe = torch.cat([s.dense()[1], B["r_F"][1], C[1]], 2)
                    blocks = [(0, 16), (16, 32), (32, 48)]
                elif name == "j_e5_br":
                    xk = torch.cat([s.x, B["e5"][0], Zk], 1)
                    xe = torch.cat([s.xe, B["e5"][1], Ze], 1)
                    Fk = torch.cat([s.dense()[0], B["e5_F"][0], B["r_F"][0], C[0]], 2)
                    Fe = torch.cat([s.dense()[1], B["e5_F"][1], B["r_F"][1], C[1]], 2)
                    blocks = [(0, 16), (16, 32), (32, 48), (48, 64)]
                elif name == "j_e5_lin":
                    xk = torch.cat([s.x, B["r"][0], Zk], 1)
                    xe = torch.cat([s.xe, B["r"][1], Ze], 1)
                    Fk = torch.cat([s.dense()[0], B["e5_F"][0], B["r_F"][0], C[0]], 2)
                    Fe = torch.cat([s.dense()[1], B["e5_F"][1], B["r_F"][1], C[1]], 2)
                    blocks = [(0, 16), (16, 32), (32, 48), (48, 64)]
                else:  # j_e5_w
                    xk = torch.cat([s.x, B["e5"][0], Zk], 1)
                    xe = torch.cat([s.xe, B["e5"][1], Ze], 1)
                    Fk = torch.cat([s.dense()[0], B["e5_F"][0], B["w_F"][0], C[0]], 2)
                    Fe = torch.cat([s.dense()[1], B["e5_F"][1], B["w_F"][1], C[1]], 2)
                    blocks = [(0, 16), (16, 32), (32, 48), (48, 64)]
                axes_key = ("axes", "lin" if name == "j_e5_lin" else "e5")
                axes = s.get(axes_key, lambda: precond_fit.Axes(xk))
                m = precond_fit.fit(xk, s.y, Fk, grid, s.K, blocks, axes=axes)
                if float(m.grad.max()) > 1e-4:
                    print(f"  not converged: {name} {task} grad {float(m.grad.max()):.1e}", flush=True)
                with torch.no_grad():
                    return torch.log_softmax(m(xe, Fe), -1)

            ts, tv, tt = texts(t)
            ta = list(ts) + list(tv)
            ll = {n: 0.0 for n in NAMES}
            sec = dict.fromkeys(NAMES, 0.0)
            for held in w._stratified_folds(ya.numpy(), n_folds=5, seed=13):
                keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
                s = w.Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep],
                            xa[held], [ta[i] for i in held])
                s.rows, s.rows_e = keep, held
                for n in NAMES:
                    t1 = time.time()
                    ll[n] = ll[n] + fit_predict(n, s, w.G24)[:, torch.arange(len(held)), ya[held]].sum(1)
                    sec[n] += time.time() - t1
            s = w.Split(xa, ya, t.K, ta, t.xt, list(tt))
            s.rows, s.rows_e = np.arange(N), None
            for n in NAMES:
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
        for q in ("families", "families_joint", "families_enc2", "families_innov"):
            with np.load(HERE / "results" / q / "bge" / f"{t}_s0.npz") as z:
                d |= {k: z[k] for k in z.files if k != "names"}
        mix = lambda v: score(d, {**{k: 1 / 6 for k in BASE}, v: 1 / 6})[0]
        r = R[t] = {"619c": score(d, BASE)[0], "j_e5": score(d, {"j_e5": 1.0})[0], "+j_e5": mix("j_e5")}
        for n in NAMES:
            r[n] = score(d, {n: 1.0})[0]
            r["+" + n] = mix(n)
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n719 Encoder innovation ({len(R)} tasks, BGE split 0): "
          f"619c {np.mean([r['619c'] for r in R.values()]):.4f}, "
          f"619c+j_e5 {np.mean([r['+j_e5'] for r in R.values()]):.4f}")
    print("\n--- Standalone family vs j_e5 ---")
    for n in NAMES:
        line(f"  {n} − j_e5", paired(R, n, "j_e5"))
        line("    without Diversity", paired(R, n, "j_e5", no))
    print("\n--- In 6-family portfolio: (619c+v) − (619c+j_e5) ---")
    for n in NAMES:
        line(f"  +{n} − +j_e5", paired(R, "+" + n, "+j_e5"))
        line("    without Diversity", paired(R, "+" + n, "+j_e5", no))
    print("\n--- Innovation vs ZCA-whitened control ---")
    for n in ("j_e5_r", "j_e5_br", "j_e5_lin"):
        line(f"  +{n} − +j_e5_w", paired(R, "+" + n, "+j_e5_w"))
        line("    without Diversity", paired(R, "+" + n, "+j_e5_w", no))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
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
            if time.time() - last >= 60 or done == len(todo):
                last = time.time()
                el = last - t0
                eta = f"{el / done * (len(todo) - done) / 60:.1f} min" if done else "?"
                print(f"[{time.strftime('%T')}] {done}/{len(todo)} failed {fail} elapsed {el / 60:.1f} min left {eta}", flush=True)
    report()


if __name__ == "__main__":
    main()
