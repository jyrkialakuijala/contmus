"""Fit every model family of the CV5 portfolios once and store its predictions, so that any
portfolio (615, 616, 617, 6153, 6154, ablations, new priors) is post-processing: portfolios.py.

    python3 family_dump.py --jobs 24 bge:0 bge:1 minilm:0      # encoder:split, 100 tasks each
    python3 family_dump.py --jobs 8 new:0 new_minilm:0         # 30 held-out tasks (texts: mteb_texts.py)
    python3 family_dump.py --jobs 1 --tasks CUADMinimum bge:0  # only tasks whose name contains it

    python3 family_dump.py --set joint --jobs 8 bge:0          # variants of the joint family, below

One process per task, one thread each (4 threads are hardly faster than 1 at n ≈ 1000, and
4 workers are). Resumable: finished files are skipped, and files appear by atomic rename, so
no locks are needed; run only one instance at a time. Progress every 60 s.

(The .npz files are not in git; results/families/<enc>_s<split>_scores.json keeps {task: {portfolio: [bits, accuracy]}}.)

results/families/<enc>/<task>_s<split>.npz holds, for the families in `names`:
  ll_<f>   (G,)        out-of-fold log-likelihood (nats) of every penalty setting
  P_<f>    (n_test, K) test probabilities of the within-family τ=1 BMA, refitted on all rows
  sec_<f>  seconds;    y_test, N (stored + validation rows), K

Families beyond ideas_wave2c.py carry text signal rather than another kernel on the embedding:
  lexlr    linear model on TF-IDF features (word 1–2-grams + char 3–5-grams), no embedding
  joint    linear model on [embedding; TF-IDF] + dense and char readings
  word     dense readings + a word 1–2-gram TF-IDF reading bank

--set joint writes results/families_joint instead, with every fit run to convergence by
precond_fit.py. Features [embedding; β·TF-IDF], readings dense + char bank, unless noted:
  jc          β = 1: `joint`, converged (the control)
  jb25 jb50 jb200 jb400   β = 0.25, 0.5, 2, 4
  jr          + the two Ricci diffusion columns
  jw          + the word 1–2-gram bank
  rc          `ricci` (embedding only), converged
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import multiprocessing as mp
import pathlib
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "families"


def out_dir(kind):
    return OUT if kind == "base" else HERE / "results" / f"families_{kind}"


def _tfidf_pair(a_txt, b_txt, **kw):
    """Sparse TF-IDF (rows unit length) fitted on a_txt only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    for min_df in (2, 1):
        try:
            v = TfidfVectorizer(sublinear_tf=True, min_df=min_df, max_features=200_000, **kw).fit(a_txt)
            break
        except ValueError:
            if min_df == 1:
                raise
    return v.transform(a_txt), v.transform(b_txt)


CHAR = dict(analyzer="char_wb", ngram_range=(3, 5))
WORD = dict(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")


def _lex_grams(s):
    """Gram matrices (train×train, eval×train) of char and word TF-IDF, cached on the split."""
    def f():
        out = {}
        for k, kw in (("char", CHAR), ("word", WORD)):
            M, E = _tfidf_pair(s.txt, s.txt_e, **kw)
            out[k] = (M @ M.T).toarray(), (E @ M.T).toarray()
        return out
    return s.get("lexgram", f)


def _lex_features(s):
    """Coordinates of the rows in the span of the training rows (kernel PCA without centring):
    Z Zᵀ = the mean of the char and word Gram matrices, so a ridge on Z is the ridge on TF-IDF."""
    import torch
    g = _lex_grams(s)
    Gk, Ge = (0.5 * (g["char"][i] + g["word"][i]) for i in (0, 1))
    w, V = np.linalg.eigh(Gk)
    keep = w > 1e-8 * w[-1]
    R = V[:, keep] / np.sqrt(w[keep])
    return torch.as_tensor(Gk @ R, dtype=s.x.dtype), torch.as_tensor(Ge @ R, dtype=s.x.dtype)


def _lex_bank(s, kind):
    import torch
    from ideas import readings_d
    from ideas_x import cos_d_from_sim, rel_ladder
    Dk, De = (cos_d_from_sim(torch.as_tensor(G)) for G in _lex_grams(s)[kind])
    taus = rel_ladder(Dk)
    return readings_d(Dk, s.Y, taus, 0.003, loo=True), readings_d(De, s.Y, taus, 0.003)


def register():
    import torch
    import ideas_wave2c as w

    def f_lexlr(s):
        Zk, Ze = s.get("lexz", lambda: _lex_features(s))
        return Zk, None, Ze, None

    def f_joint(s):
        Zk, Ze = s.get("lexz", lambda: _lex_features(s))
        Fk, Fe = w._cat(s.dense(), _lex_bank(s, "char"))
        return torch.cat([s.x, Zk], 1), Fk, torch.cat([s.xe, Ze], 1), Fe

    def f_word(s):
        Fk, Fe = w._cat(s.dense(), _lex_bank(s, "word"))
        return s.x, Fk, s.xe, Fe

    w.FAMILIES["lexlr"] = (f_lexlr, w.LR_GRID, None, True)
    w.FAMILIES["joint"] = (f_joint, w.G24, w.B32, True)
    w.FAMILIES["word"] = (f_word, w.G24, w.B32, True)
    return w


JOINT_BETA = {"jc": 1.0, "jb25": 0.25, "jb50": 0.5, "jb200": 2.0, "jb400": 4.0, "jr": 1.0, "jw": 1.0}


def joint_set(w):
    """{family: (None, grid, None, None)} and fit_predict(name, split, grid) of --set joint."""
    import torch
    import precond_fit

    def fit_predict(name, s, grid):
        if name == "rc":
            xk, Fk, xe, Fe = w.f_ricci(s)
            blocks = w.B16
        else:
            Zk, Ze = s.get("lexz", lambda: _lex_features(s))
            b = JOINT_BETA[name]
            xk, xe = torch.cat([s.x, b * Zk], 1), torch.cat([s.xe, b * Ze], 1)
            Fk, Fe = s.get("jF", lambda: w._cat(s.dense(), _lex_bank(s, "char")))
            blocks = w.B32
            if name == "jr":
                Fk, Fe = w._cat((Fk, Fe), w._ricci_diffusion_pair(s.x, s.Y, s.xe, s.K, a=w.A))
            if name == "jw":
                Fk, Fe = w._cat((Fk, Fe), _lex_bank(s, "word"))
                blocks = w.B32 + [(32, 48)]
        axes = s.get(("axes", "rc" if name == "rc" else JOINT_BETA[name]), lambda: precond_fit.Axes(xk))
        m = precond_fit.fit(xk, s.y, Fk, grid, s.K, blocks, axes=axes)
        worst = float(m.grad.max())
        if worst > 1e-4:
            print(f"  not converged: {name} K={s.K} n={len(xk)} gradient {worst:.1e}", flush=True)
        with torch.no_grad():
            return torch.log_softmax(m(xe, Fe), -1)

    return {n: (None, w.G24, None, None) for n in (*JOINT_BETA, "rc")}, fit_predict


def run(job):
    enc, task, split, kind = job
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_default_dtype(torch.float64)
        import ideas
        import sslr  # noqa: F401
        from ideas_x import texts
        w = register()
        fams, fit_predict = joint_set(w) if kind == "joint" else (w.FAMILIES, w._fit_predict)
        t = ideas.Task(task if enc == "bge" else f"{enc}/{task}", split)
        path = out_dir(kind) / enc / f"{task}_s{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        res = dict(K=t.K, y_test=t.yt.numpy(), names=np.array(list(fams)))
        xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
        N = res["N"] = len(xa)
        if t.K >= 2:
            ts, tv, tt = texts(t)
            ta = list(ts) + list(tv)
            ll = {n: 0.0 for n in fams}
            sec = dict.fromkeys(fams, 0.0)
            for held in w._stratified_folds(ya.numpy(), n_folds=5, seed=13):
                keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
                s = w.Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep],
                            xa[held], [ta[i] for i in held])
                for n, (_, grid, _, _) in fams.items():
                    t1 = time.time()
                    ll[n] = ll[n] + fit_predict(n, s, grid)[:, torch.arange(len(held)), ya[held]].sum(1)
                    sec[n] += time.time() - t1
            s = w.Split(xa, ya, t.K, ta, t.xt, list(tt))
            for n, (_, grid, _, _) in fams.items():
                t1 = time.time()
                _, wg = w._family_bma_from_ll(ll[n])
                _, wa, ga = w._active_subset(wg, grid)
                P = torch.einsum("g,gnk->nk", wa, fit_predict(n, s, ga).exp())
                if not torch.isfinite(P).all() or not torch.isfinite(ll[n]).all():
                    raise FloatingPointError(f"non-finite predictions in family {n}")
                res[f"ll_{n}"], res[f"P_{n}"] = ll[n].numpy(), P.numpy().astype(np.float32)
                res[f"sec_{n}"] = sec[n] + time.time() - t1
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **res)
        os.replace(tmp, path)
        return job, time.time() - t0, None
    except Exception:
        return job, time.time() - t0, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="+", help="encoder:split, e.g. bge:1 minilm:0")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--set", default="base", choices=["base", "joint"])
    args = ap.parse_args()
    dev = sorted(p.name[:-len("_s0.json")] for p in (HERE / "results/sslr/mteb_lowc/bge").glob("*_s0.json"))

    def names(e):                                  # a held-out pool (new, new_minilm) lists its own tasks
        own = HERE / "cache" / "mteb" / e / "tasks.txt"
        return own.read_text().split() if own.exists() else dev

    jobs = [(e, n, int(sp), args.set) for e, sp in (p.split(":") for p in args.pools) for n in names(e)
            if args.tasks in n and not (out_dir(args.set) / e / f"{n}_s{sp}.npz").exists()]
    total, done, fail, t0 = len(jobs), 0, 0, time.time()
    print(f"{total} jobs, {args.jobs} processes", flush=True)
    # One fresh process per task keeps the memory of one task from adding to the next.
    with mp.get_context("spawn").Pool(args.jobs, maxtasksperchild=1) as pool:
        it, last = pool.imap_unordered(run, jobs), t0
        while done < total:
            try:
                job, sec, err = it.next(timeout=max(1.0, 60 - (time.time() - last)))
                done += 1
                if err:
                    fail += 1
                    print(f"FAILED {job}\n{err}", flush=True)
            except mp.TimeoutError:
                pass
            if time.time() - last >= 60 or done == total:
                last = time.time()
                el = last - t0
                eta = f"{el / done * (total - done) / 3600:.2f} h" if done else "?"
                print(f"[{time.strftime('%F %T')}] {done}/{total} failed {fail} elapsed {el / 3600:.2f} h "
                      f"left {eta}", flush=True)


if __name__ == "__main__":
    main()
