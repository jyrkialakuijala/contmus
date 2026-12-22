"""Creative Experiment C — Idea 718: Matched Case-Control Conditional Likelihood & Local Boundary Metric.
Plan in research/idea_notes.md.

    ../.venv/bin/python matched_cc_bench.py --jobs 8 [--tasks A,B] [--report]

Part 1 (cc_lr vs rand_cc_lr): conditional pairwise logistic regression on k=5 nearest opposite-class
neighbours (cancelling shared confounders in Δ = x_i - x_j), evaluated standalone and blended with base_j LR.
Part 2 (j_e5_cc vs j_e5_randm): full-rank local boundary metric A = (M_same + γI)^{-1/2} (M_opp + δI)^{1/2}
built from matched opposite- vs same-class neighbour differences, added as a 4th reading bank to j_e5.

Saves results/families_cc/bge/<task>_s0.npz (for part 2) and results/matched_cc_lr.json (for part 1).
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
OUT_FAM = HERE / "results" / "families_cc" / "bge"
OUT_LR = HERE / "results" / "matched_cc_lr"
K_NEIGH = 5
NAMES = ("j_e5_cc", "j_e5_randm")


def _local_metric_pair(X_tr_t, y_tr_t, X_ev_t, matched=True, k=K_NEIGH):
    """Build full-rank local discriminant transform A = (M_same + γI)^{-1/2} (M_opp + δI)^{1/2}
    from nearest (matched=True) or random (matched=False) opposite- and same-class pairs.
    Returns unit-normalized transformed embeddings (tr, ev)."""
    import torch
    X = X_tr_t.numpy().astype(np.float64)
    Xe = X_ev_t.numpy().astype(np.float64)
    y = y_tr_t.numpy().astype(np.int64)
    N, D = X.shape
    mu = X.mean(0, keepdims=True)
    Xc, Xec = X - mu, Xe - mu

    # Cosine distance on X (assumed unit-norm or concatenated unit-norm blocks)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    dist = np.clip(1.0 - Xn @ Xn.T, 0.0, 2.0)

    rng = np.random.default_rng(718)

    def pair_cov(same_flag):
        # Collect pairs (i, j) with weights w_ij
        I_list, J_list, D_list = [], [], []
        for i in range(N):
            mask = (y == y[i]) if same_flag else (y != y[i])
            if same_flag:
                mask[i] = False
            cand = np.flatnonzero(mask)
            if len(cand) == 0:
                continue
            kk = min(k, len(cand))
            if matched:
                ds = dist[i, cand]
                top = np.argpartition(ds, kk - 1)[:kk]
                chosen = cand[top]
                d_ch = ds[top]
            else:
                chosen = rng.choice(cand, size=kk, replace=False)
                d_ch = np.ones(kk, dtype=np.float64)
            I_list.append(np.full(kk, i, dtype=np.int64))
            J_list.append(chosen)
            D_list.append(d_ch)
        if not I_list:
            return np.eye(D, dtype=np.float64)
        ii = np.concatenate(I_list)
        jj = np.concatenate(J_list)
        dd = np.concatenate(D_list)
        if matched:
            tau = max(float(np.median(dd)), 1e-3)
            w = np.exp(-dd / tau)
        else:
            w = np.ones_like(dd)
        w /= w.sum()
        diff = Xc[ii] - Xc[jj]
        # Weighted covariance: (diff.T * w) @ diff
        M = (diff.T * w) @ diff
        tr = float(np.trace(M))
        return M * (D / max(tr, 1e-12))

    M_opp = pair_cov(same_flag=False)
    M_same = pair_cov(same_flag=True)
    # Regularized whitened local discriminant: (M_same + I)^{-1/2} (M_opp + I)^{1/2}
    # (both normalized to trace D, so + I corresponds to 50% isotropic shrinkage)
    es, Vs = np.linalg.eigh(M_same)
    eo, Vo = np.linalg.eigh(M_opp)
    inv_sqrt_same = Vs @ ((1.0 / np.sqrt(np.maximum(es, 0.0) + 1.0))[:, None] * Vs.T)
    sqrt_opp = Vo @ (np.sqrt(np.maximum(eo, 0.0) + 1.0)[:, None] * Vo.T)
    A = inv_sqrt_same @ sqrt_opp

    Z_tr = Xc @ A
    Z_ev = Xec @ A
    Z_tr /= np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-12)
    Z_ev /= np.maximum(np.linalg.norm(Z_ev, axis=1, keepdims=True), 1e-12)
    return torch.as_tensor(Z_tr, dtype=X_tr_t.dtype), torch.as_tensor(Z_ev, dtype=X_ev_t.dtype)


def _fit_conditional_cc_lr(X_tr, y_tr, X_ev, K, dist_mat, matched=True, k=K_NEIGH):
    """Part 1 (Idea 718 literal): conditional logistic regression on matched (or random)
    opposite-class difference vectors Δ = x_i - x_j, calibrated on training rows.
    Works in thin-SVD space (fast, exact) for any K >= 2."""
    from scipy.optimize import minimize

    N, D = X_tr.shape
    mu = X_tr.mean(0, keepdims=True)
    Xc, Xec = X_tr - mu, X_ev - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    keep = S > 1e-6 * S[0]
    Z = U[:, keep] * S[keep]       # (N, r)
    Ze = Xec @ Vt[keep].T          # (N_ev, r)
    r = Z.shape[1]

    rng = np.random.default_rng(718)
    I_list, J_list, D_list = [], [], []
    for i in range(N):
        cand = np.flatnonzero(y_tr != y_tr[i])
        if len(cand) == 0:
            continue
        kk = min(k, len(cand))
        if matched:
            ds = dist_mat[i, cand]
            top = np.argpartition(ds, kk - 1)[:kk]
            chosen, d_ch = cand[top], ds[top]
        else:
            chosen = rng.choice(cand, size=kk, replace=False)
            d_ch = np.ones(kk, dtype=np.float64)
        I_list.append(np.full(kk, i, dtype=np.int64))
        J_list.append(chosen)
        D_list.append(d_ch)
    ii, jj, dd = np.concatenate(I_list), np.concatenate(J_list), np.concatenate(D_list)
    yi, yj = y_tr[ii], y_tr[jj]
    if matched:
        tau = max(float(np.median(dd)), 1e-3)
        w = np.exp(-dd / tau)
    else:
        w = np.ones_like(dd)
    w /= w.sum()
    # Fit conditional pairwise LR over 5 ridge penalties (using LW = Z @ W identity: O(N*r*K + P))
    lams = np.logspace(-4.5, -0.5, 5)
    out_tr, out_ev = [], []
    for lam in lams:
        def obj_grad(flat):
            W = flat.reshape(r, K)
            LW = Z @ W  # (N, K)
            m = LW[ii, yi] - LW[ii, yj] - LW[jj, yi] + LW[jj, yj]
            loss = float(np.dot(w, np.logaddexp(0.0, -m))) + 0.5 * lam * float((W * W).sum())
            s = -w / (1.0 + np.exp(np.clip(m, -40.0, 40.0)))
            G_lw = np.zeros((N, K), dtype=np.float64)
            np.add.at(G_lw, (ii, yi), s)
            np.add.at(G_lw, (ii, yj), -s)
            np.add.at(G_lw, (jj, yi), -s)
            np.add.at(G_lw, (jj, yj), s)
            G = Z.T @ G_lw + lam * W
            return loss, G.ravel()

        res = minimize(obj_grad, np.zeros(r * K), jac=True, method="L-BFGS-B", options={"maxiter": 120})
        W = res.x.reshape(r, K)
        # Center columns per row (invariant in softmax)
        L_tr = Z @ W
        L_ev = Ze @ W
        L_tr -= L_tr.mean(1, keepdims=True)
        L_ev -= L_ev.mean(1, keepdims=True)
        out_tr.append(L_tr)
        out_ev.append(L_ev)
    return out_tr, out_ev


def _calibrate_logits(L_tr, y_tr, L_ev, K):
    """Fit scalar temperature beta > 0 and class bias b on training rows."""
    from scipy.optimize import minimize
    N = len(y_tr)
    sc = max(float(L_tr.std()), 1e-6)
    S_tr, S_ev = L_tr / sc, L_ev / sc

    def obj_grad(th):
        beta, b = th[0], th[1:]
        Z = beta * S_tr + b[None, :]
        Zm = Z - Z.max(1, keepdims=True)
        E = np.exp(Zm)
        P = E / E.sum(1, keepdims=True)
        lse = Z.max(1) + np.log(E.sum(1))
        loss = float((lse - Z[np.arange(N), y_tr]).mean()) + 1e-4 * (beta * beta + float((b * b).sum()))
        diff = P
        diff[np.arange(N), y_tr] -= 1.0
        diff /= N
        return loss, np.concatenate([[float((diff * S_tr).sum()) + 2e-4 * beta], diff.sum(0) + 2e-4 * b])

    res = minimize(obj_grad, np.zeros(K + 1), jac=True, method="L-BFGS-B",
                   bounds=[(0.0, None)] + [(None, None)] * K)
    beta, b = res.x[0], res.x[1:]
    Z = beta * S_ev + b[None, :]
    Z -= Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def _std_lr_logits(X_tr, y_tr, X_ev, K):
    """Standard multinomial ridge LR on thin SVD of X_tr, returning list of calibrated log_probs over 5 lams."""
    from scipy.optimize import minimize
    N = len(y_tr)
    mu = X_tr.mean(0, keepdims=True)
    Xc, Xec = X_tr - mu, X_ev - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    keep = S > 1e-6 * S[0]
    Z = U[:, keep] * S[keep]
    Ze = Xec @ Vt[keep].T
    r = Z.shape[1]
    lams = np.logspace(-4.5, -0.5, 5)
    out = []
    for lam in lams:
        def obj_grad(flat):
            W = flat[:r * K].reshape(r, K)
            b = flat[r * K:]
            L = Z @ W + b[None, :]
            Lm = L - L.max(1, keepdims=True)
            E = np.exp(Lm)
            P = E / E.sum(1, keepdims=True)
            lse = L.max(1) + np.log(E.sum(1))
            loss = float((lse - L[np.arange(N), y_tr]).mean()) + 0.5 * lam * float((W * W).sum())
            diff = P
            diff[np.arange(N), y_tr] -= 1.0
            diff /= N
            gW = Z.T @ diff + lam * W
            gb = diff.sum(0)
            return loss, np.concatenate([gW.ravel(), gb])

        res = minimize(obj_grad, np.zeros(r * K + K), jac=True, method="L-BFGS-B", options={"maxiter": 120})
        W, b = res.x[:r * K].reshape(r, K), res.x[r * K:]
        L = Ze @ W + b[None, :]
        L -= L.max(1, keepdims=True)
        out.append(L - np.log(np.exp(L).sum(1, keepdims=True)))
    return out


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
        OUT_FAM.mkdir(parents=True, exist_ok=True)
        OUT_LR.mkdir(parents=True, exist_ok=True)
        fam_path = OUT_FAM / f"{task}_s0.npz"
        lr_path = OUT_LR / f"{task}_s0.json"

        res = dict(K=t.K, y_test=t.yt.numpy(), names=np.array(list(NAMES)))
        xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
        N = res["N"] = len(xa)
        lr_out = {}

        if t.K >= 2:
            u = ideas.Task(f"e5/{task}", 0)
            assert len(u.xs) == len(t.xs) and (u.yt == t.yt).all() and (u.ys == t.ys).all()
            E5 = tuple(torch.nn.functional.normalize(v, dim=1) for v in (torch.cat([u.xs, u.xv]), u.xt))
            ts, tv, tt = texts(t)
            ta = list(ts) + list(tv)
            folds = list(w._stratified_folds(ya.numpy(), n_folds=5, seed=13))

            # --- Part 2: j_e5_cc & j_e5_randm (full-rank matched-pair local metric bank) ---
            def e5_and_metrics(s):
                def f():
                    a_e = E5[0][s.rows]
                    b_e = E5[1] if s.rows_e is None else E5[0][s.rows_e]
                    Dk = dist(a_e, a_e)
                    taus = rel_ladder(Dk)
                    Fe5 = (readings_d(Dk, s.Y, taus, w.A, loo=True), readings_d(dist(b_e, a_e), s.Y, taus, w.A))
                    # Concatenated [BGE; e5] for local boundary metric
                    ab_tr = torch.cat([s.x, a_e], 1)
                    ab_ev = torch.cat([s.xe, b_e], 1)
                    out = {"e5": (a_e, b_e, Fe5)}
                    for key, mflag in (("cc", True), ("randm", False)):
                        z_tr, z_ev = _local_metric_pair(ab_tr, s.y, ab_ev, matched=mflag)
                        Dm = dist(z_tr, z_tr)
                        tm = rel_ladder(Dm)
                        out[key] = (readings_d(Dm, s.Y, tm, w.A, loo=True), readings_d(dist(z_ev, z_tr), s.Y, tm, w.A))
                    return out
                return s.get("cc_banks", f)

            def fit_predict(name, s, grid):
                Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
                C = s.get("charF", lambda: fd._lex_bank(s, "char"))
                B = e5_and_metrics(s)
                ae, be, Fe5 = B["e5"]
                Mbank = B["cc"] if name == "j_e5_cc" else B["randm"]
                xk = torch.cat([s.x, ae, Zk], 1)
                xe = torch.cat([s.xe, be, Ze], 1)
                Fk = torch.cat([s.dense()[0], Fe5[0], Mbank[0], C[0]], 2)
                Fe = torch.cat([s.dense()[1], Fe5[1], Mbank[1], C[1]], 2)
                blocks = [(0, 16), (16, 32), (32, 48), (48, 64)]
                axes = s.get("axes_e5", lambda: precond_fit.Axes(xk))
                m = precond_fit.fit(xk, s.y, Fk, grid, s.K, blocks, axes=axes)
                if float(m.grad.max()) > 1e-4:
                    print(f"  not converged: {name} {task} grad {float(m.grad.max()):.1e}", flush=True)
                with torch.no_grad():
                    return torch.log_softmax(m(xe, Fe), -1)

            ll = {n: 0.0 for n in NAMES}
            sec = dict.fromkeys(NAMES, 0.0)

            # Part 1 storage: OOF log-probs for base_j, cc_lr, rand_cc_lr (5 lams each)
            oof_base = np.zeros((5, N, t.K), dtype=np.float64)
            oof_cc = np.zeros((5, N, t.K), dtype=np.float64)
            oof_rand = np.zeros((5, N, t.K), dtype=np.float64)

            for held in folds:
                keep = np.setdiff1d(np.arange(N), held, assume_unique=True)
                s = w.Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep],
                            xa[held], [ta[i] for i in held])
                s.rows, s.rows_e = keep, held
                for n in NAMES:
                    t1 = time.time()
                    ll[n] = ll[n] + fit_predict(n, s, w.G24)[:, torch.arange(len(held)), ya[held]].sum(1)
                    sec[n] += time.time() - t1

                # Part 1 on same fold
                Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
                ae, be, _ = e5_and_metrics(s)["e5"]
                X_k = torch.cat([s.x, ae, Zk], 1).numpy()
                X_h = torch.cat([s.xe, be, Ze], 1).numpy()
                yk_np = ya[keep].numpy()
                # Cosine dist on [BGE; e5] for matching
                AB = torch.cat([s.x, ae], 1).numpy()
                AB /= np.maximum(np.linalg.norm(AB, axis=1, keepdims=True), 1e-12)
                dmat = np.clip(1.0 - AB @ AB.T, 0.0, 2.0)
                for li, lp in enumerate(_std_lr_logits(X_k, yk_np, X_h, t.K)):
                    oof_base[li, held] = lp
                for kind_arr, mflag in ((oof_cc, True), (oof_rand, False)):
                    tr_ls, ev_ls = _fit_conditional_cc_lr(X_k, yk_np, X_h, t.K, dmat, matched=mflag)
                    for li in range(5):
                        kind_arr[li, held] = _calibrate_logits(tr_ls[li], yk_np, ev_ls[li], t.K)

            # Full-train fit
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

            # Part 1 full-train + CV selection of lam and blend alpha
            Zk, Ze = s.get("lexz", lambda: fd._lex_features(s))
            ae, be, _ = e5_and_metrics(s)["e5"]
            X_all = torch.cat([s.x, ae, Zk], 1).numpy()
            X_te = torch.cat([s.xe, be, Ze], 1).numpy()
            ya_np, yt_np = ya.numpy(), t.yt.numpy()
            AB = torch.cat([s.x, ae], 1).numpy()
            AB /= np.maximum(np.linalg.norm(AB, axis=1, keepdims=True), 1e-12)
            dmat = np.clip(1.0 - AB @ AB.T, 0.0, 2.0)

            te_base = np.stack(_std_lr_logits(X_all, ya_np, X_te, t.K), axis=0)
            te_cc = np.zeros_like(te_base)
            te_rand = np.zeros_like(te_base)
            for out_arr, mflag in ((te_cc, True), (te_rand, False)):
                tr_ls, ev_ls = _fit_conditional_cc_lr(X_all, ya_np, X_te, t.K, dmat, matched=mflag)
                for li in range(5):
                    out_arr[li] = _calibrate_logits(tr_ls[li], ya_np, ev_ls[li], t.K)

            def nll_bits(lp, y):
                return float(-lp[np.arange(len(y)), y].mean() / np.log(2))

            j_b = int(np.argmin([nll_bits(oof_base[li], ya_np) for li in range(5)]))
            lr_out["base"] = nll_bits(te_base[j_b], yt_np)
            for name, oof_c, te_c in (("cc", oof_cc, te_cc), ("rand", oof_rand, te_rand)):
                j_c = int(np.argmin([nll_bits(oof_c[li], ya_np) for li in range(5)]))
                lr_out[f"{name}_alone"] = nll_bits(te_c[j_c], yt_np)
                best_cv, best_te = float("inf"), lr_out["base"]
                for al in (0.0, 0.1, 0.25, 0.5, 1.0):
                    # Log-linear blend of calibrated logits
                    L_cv = (1 - al) * oof_base[j_b] + al * oof_c[j_c]
                    L_cv -= L_cv.max(1, keepdims=True)
                    L_cv -= np.log(np.exp(L_cv).sum(1, keepdims=True))
                    cv_b = nll_bits(L_cv, ya_np)
                    if cv_b < best_cv:
                        L_te = (1 - al) * te_base[j_b] + al * te_c[j_c]
                        L_te -= L_te.max(1, keepdims=True)
                        L_te -= np.log(np.exp(L_te).sum(1, keepdims=True))
                        best_cv, best_te = cv_b, nll_bits(L_te, yt_np)
                lr_out[f"{name}_blend"] = best_te

        tmp = fam_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **res)
        os.replace(tmp, fam_path)
        lr_path.write_text(json.dumps(lr_out))
        return task, time.time() - t0, None
    except Exception:
        return task, time.time() - t0, traceback.format_exc()


def report():
    from added_family import BASE, family, line, paired
    from portfolios import score
    no = lambda t: family(t) != "legal: Diversity"

    # Part 1 report
    L = {}
    for f in sorted(OUT_LR.glob("*_s0.json")):
        d = json.loads(f.read_text())
        if d:
            L[f.name[:-len("_s0.json")]] = d
    if L:
        print(f"\n=== Part 1: 718 Matched Case-Control LR ({len(L)} tasks, base {np.mean([r['base'] for r in L.values()]):.4f}) ===")
        for a, b in (("cc_alone", "base"), ("rand_alone", "base"), ("cc_alone", "rand_alone"),
                     ("cc_blend", "base"), ("rand_blend", "base"), ("cc_blend", "rand_blend")):
            line(f"  {a} − {b}", paired(L, a, b))
            line("    without Diversity", paired(L, a, b, no))

    # Part 2 report
    R = {}
    for f in sorted(glob.glob(str(OUT_FAM / "*_s0.npz"))):
        if ".tmp" in f:
            continue
        t = pathlib.Path(f).name[:-len("_s0.npz")]
        d = {}
        for q in ("families", "families_joint", "families_enc2", "families_cc"):
            with np.load(HERE / "results" / q / "bge" / f"{t}_s0.npz") as z:
                d |= {k: z[k] for k in z.files if k != "names"}
        mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
        R[t] = {
            "619+e5": mix("j_e5"),
            "j_e5": score(d, {"j_e5": 1.0})[0],
            "j_e5_cc": score(d, {"j_e5_cc": 1.0})[0],
            "j_e5_randm": score(d, {"j_e5_randm": 1.0})[0],
            "rep_cc": mix("j_e5_cc"),
            "rep_randm": mix("j_e5_randm"),
            "add_cc": mix("j_e5", "j_e5_cc"),
            "add_randm": mix("j_e5", "j_e5_randm"),
        }
    print(f"\n=== Part 2: 718 Local Boundary Metric Bank ({len(R)} tasks, 619+e5 {np.mean([r['619+e5'] for r in R.values()]):.4f}) ===")
    for a, b in (("j_e5_cc", "j_e5"), ("j_e5_randm", "j_e5"), ("j_e5_cc", "j_e5_randm"),
                 ("add_cc", "619+e5"), ("add_randm", "619+e5"), ("add_cc", "add_randm"),
                 ("rep_cc", "619+e5")):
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
    names = (HERE / "cache/mteb/tasks.txt").read_text().split()
    todo = [n for n in names if a.tasks in n and not (OUT_FAM / f"{n}_s0.npz").exists()]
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
