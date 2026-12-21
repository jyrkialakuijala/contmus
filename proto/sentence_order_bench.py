"""Screening bench for sentence-structure ideas (702, 705, 706) on BGE split 0.
Plan in research/idea_notes.md.

    HF_HUB_OFFLINE=1 ../.venv/bin/python sentence_order_bench.py [--tasks A,B] [--report]

702  pairs_sym / pairs_diag  Distinct-sentence outer products (i ≠ j) vs within-sentence (i = j) control
     pairs_lr                Learned rank-8 bilinear pairs in full 768-d sentence space
706  levy / levy_shuf        Antisymmetric Lévy area (i < j) vs sentence-shuffled control
705  leaky / leaky_shuf      Forward−backward leaky integrator drift (α=0.5, 0.8) vs shuffled control
"""
import argparse
import json
import time

import numpy as np
import torch

import ideas
from added_family import family, line, paired
from embed_units import embed_units
from embed_windows import DIR, HERE, TEXTS, Encoder
from ideas_x import split_index
from joint_screen_bench import fit_svd as fit
from prior_bench import bits, logits
from sentence_pool import Pool
from sentence_weights import stratified
from text_units import paragraphs, sentences

BETAS = (0.0, 0.25, 0.5, 1.0)
PCA_R = 32
PAIR_RANK = 8
PAIR_LAMBDAS = np.logspace(-4.5, -2, 6)
BLOCKS = ("pairs_sym", "pairs_diag", "levy", "levy_shuf", "leaky", "leaky_shuf")
OUT = HERE / "results" / "sentence_order_fold_cv.json"


def _unit_or_zero(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return np.where(n > 1e-6, M / np.maximum(n, 1e-12), 0.0).astype(np.float32)


def build_sentence_features(E_np, counts, N, r=PCA_R, row_ids=None):
    """Given sentence embeddings E_np (total_sents, 768) and per-doc sentence counts (len = N_all),
    fit PCA(r) on training sentences only (first sum(counts[:N]) sentences) and compute:
      mean_s, pairs_sym, pairs_diag, levy, levy_shuf, leaky, leaky_shuf."""
    n_all = len(counts)
    dim = E_np.shape[1]
    r = min(r, dim)
    offsets = np.zeros(n_all + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    m_tr = int(offsets[N])

    # Training sentence mean & top-r PCA (standardized to unit variance per axis)
    mu = E_np[:m_tr].mean(0, keepdims=True)
    Ec = E_np - mu
    C = (Ec[:m_tr].T @ Ec[:m_tr]) / max(m_tr, 1)
    eig, V = np.linalg.eigh(C.astype(np.float64))
    idx = np.argsort(eig)[::-1][:r]
    V_r = V[:, idx].astype(np.float32)
    std_r = np.sqrt(np.maximum(eig[idx], 1e-6)).astype(np.float32)
    Z = (Ec @ V_r) / std_r[None, :]  # (total_sents, r)

    tri_u = np.triu_indices(r, 0)     # r*(r+1)//2 = 528
    tri_s = np.triu_indices(r, 1)     # r*(r-1)//2 = 496

    mean_s = np.zeros((n_all, dim), np.float32)
    pairs_sym = np.zeros((n_all, len(tri_u[0])), np.float32)
    pairs_diag = np.zeros((n_all, len(tri_u[0])), np.float32)
    levy = np.zeros((n_all, len(tri_s[0])), np.float32)
    levy_shuf = np.zeros((n_all, len(tri_s[0])), np.float32)
    leaky = np.zeros((n_all, dim * 2), np.float32)
    leaky_shuf = np.zeros((n_all, dim * 2), np.float32)

    if row_ids is None:
        row_ids = np.arange(n_all)
    for i in range(n_all):
        a, b = int(offsets[i]), int(offsets[i + 1])
        m = b - a
        S = E_np[a:b]
        mean_s[i] = S.mean(0)
        if m < 2:
            continue
        zi = Z[a:b]
        # 702: within-sentence (i=j) and distinct-sentence (i!=j) outer products
        diag_mat = (zi.T @ zi) / m
        s_sum = zi.sum(0)
        sym_mat = (np.outer(s_sum, s_sum) - zi.T @ zi) / (m * (m - 1))
        pairs_diag[i] = diag_mat[tri_u]
        pairs_sym[i] = sym_mat[tri_u]

        # 706: Lévy area (antisymmetric i < j)
        pref = np.zeros_like(zi)
        pref[1:] = np.cumsum(zi[:-1], axis=0)
        cross = pref.T @ zi
        area = (cross - cross.T) / (m * (m - 1))
        levy[i] = area[tri_s]

        # Shuffled order for controls
        perm = np.random.default_rng([17, int(row_ids[i])]).permutation(m)
        zp = zi[perm]
        pref_p = np.zeros_like(zp)
        pref_p[1:] = np.cumsum(zp[:-1], axis=0)
        cross_p = pref_p.T @ zp
        area_p = (cross_p - cross_p.T) / (m * (m - 1))
        levy_shuf[i] = area_p[tri_s]

        # 705: Forward - backward leaky drift at α = 0.5, 0.8
        Sp = S[perm]
        drifts, drifts_p = [], []
        idx_m = np.arange(m, dtype=np.float32)
        for alpha in (0.5, 0.8):
            w_bwd = alpha ** idx_m
            w_bwd /= w_bwd.sum()
            w_fwd = w_bwd[::-1]
            d = w_fwd @ S - w_bwd @ S
            dp = w_fwd @ Sp - w_bwd @ Sp
            drifts.append(d / max(np.linalg.norm(d), 1e-12))
            drifts_p.append(dp / max(np.linalg.norm(dp), 1e-12))
        leaky[i] = np.concatenate(drifts)
        leaky_shuf[i] = np.concatenate(drifts_p)

    return {
        "mean_s": _unit_or_zero(mean_s),
        "pairs_sym": _unit_or_zero(pairs_sym),
        "pairs_diag": _unit_or_zero(pairs_diag),
        "levy": _unit_or_zero(levy),
        "levy_shuf": _unit_or_zero(levy_shuf),
        "leaky": _unit_or_zero(leaky),
        "leaky_shuf": _unit_or_zero(leaky_shuf),
    }


def train_learned_pairs(train_d, test_d, y, yt, K, dev):
    """702 learned low-rank bilinear pairs in full 768-d sentence space:
       logit_k = b_k + w_k·x + mean_i(v_k·s_i) + Σ_r α_{k,r} * pair_r(S)
       where pair_r(S) = ((Σ u_r·s_i)(Σ p_r·s_i) − Σ (u_r·s_i)(p_r·s_i)) / (m(m−1)) for m≥2 else 0.
    Uses 6 lambdas matching sentence_pool.py."""
    N, P = len(y), len(PAIR_LAMBDAS)
    lam = torch.tensor(PAIR_LAMBDAS, dtype=torch.float32, device=dev)
    dim = train_d.E.shape[1]

    # Preconditioners in eigenbases of x and sentences
    ex, Vx = torch.linalg.eigh(train_d.x.T @ train_d.x / N)
    W1 = (1 / train_d.size[train_d.row])[:, None] * train_d.E / N
    es, Vs = torch.linalg.eigh(train_d.E.T @ W1)
    tr_d = Pool(train_d.x @ Vx, train_d.E @ Vs, train_d.row)
    te_d = Pool(test_d.x @ Vx, test_d.E @ Vs, test_d.row)

    def pair_feat(d, u, p):
        # u, p: (P, 768, R); d.E: (m, 768) -> proj: (P, m, R)
        a = torch.einsum("md,pdr->pmr", d.E, u)
        b = torch.einsum("md,pdr->pmr", d.E, p)
        sa = torch.zeros(P, d.n, PAIR_RANK, device=dev).index_add(1, d.row, a)
        sb = torch.zeros(P, d.n, PAIR_RANK, device=dev).index_add(1, d.row, b)
        sab = torch.zeros(P, d.n, PAIR_RANK, device=dev).index_add(1, d.row, a * b)
        denom = (d.size * (d.size - 1)).clamp(min=1.0)[None, :, None]
        mask = (d.size >= 2).float()[None, :, None]
        return mask * (sa * sb - sab) / denom

    def forward(d, th):
        z = d.x @ th["w"] + th["b"][:, None] + d.mean(d.E @ th["v"])
        pf = pair_feat(d, th["u"], th["p"])
        return z + torch.einsum("pnr,prk->pnk", pf, th["a"])

    g = np.random.default_rng(29)
    # Small random init on u, p so gradient wrt pair term is nonzero
    u0 = torch.as_tensor(g.normal(scale=0.05, size=(dim, PAIR_RANK)), dtype=torch.float32, device=dev)
    p0 = torch.as_tensor(g.normal(scale=0.05, size=(dim, PAIR_RANK)), dtype=torch.float32, device=dev)
    th = {
        "w": torch.zeros(P, dim, K, device=dev),
        "v": torch.zeros(P, dim, K, device=dev),
        "b": torch.zeros(P, K, device=dev),
        "u": u0.expand(P, -1, -1).clone(),
        "p": p0.expand(P, -1, -1).clone(),
        "a": torch.zeros(P, PAIR_RANK, K, device=dev),
    }
    lu = 1e-2
    pre = {
        "w": 1 / (1.25 * ex.clamp(min=0) + lam[:, None])[:, :, None],
        "v": 1 / (1.25 * es.clamp(min=0) + lam[:, None])[:, :, None],
        "b": torch.ones(P, 1, device=dev),
        "u": 1 / (1.25 * es.clamp(min=0) + lu)[None, :, None].expand(P, -1, PAIR_RANK),
        "p": 1 / (1.25 * es.clamp(min=0) + lu)[None, :, None].expand(P, -1, PAIR_RANK),
        "a": 1 / (1.0 + lam[:, None, None]).expand(P, PAIR_RANK, K),
    }
    keys = list(th)
    shape = lambda s, t: s.view(-1, *[1] * (t.dim() - 1))

    def value(t):
        ll = torch.log_softmax(forward(tr_d, t), -1).gather(2, y.expand(P, -1)[..., None])[..., 0]
        reg = lam / 2 * ((t["w"] ** 2).sum((1, 2)) + (t["v"] ** 2).sum((1, 2)) + (t["a"] ** 2).sum((1, 2)))
        reg = reg + lu / 2 * ((t["u"] ** 2).sum((1, 2)) + (t["p"] ** 2).sum((1, 2)))
        return -ll.mean(1) + reg

    def grad(t):
        t = {k: v.detach().requires_grad_(True) for k, v in t.items()}
        f = value(t)
        return f.detach(), dict(zip(keys, torch.autograd.grad(f.sum(), [t[k] for k in keys])))

    size = torch.ones(P, device=dev)
    cur, look, mom = dict(th), dict(th), torch.ones(P, device=dev)
    with torch.no_grad():
        best = value(cur)
    for _ in range(200):
        _, gr = grad(look)
        with torch.no_grad():
            new = {k: look[k] - shape(size, look[k]) * pre[k] * gr[k] for k in keys}
            f = value(new)
            ok = f <= best + 1e-7 * best.abs()
            m2 = (1 + torch.sqrt(1 + 4 * mom ** 2)) / 2
            for k in keys:
                o = shape(ok, new[k])
                nxt = torch.where(o, new[k], cur[k])
                look[k] = nxt + torch.where(o, shape((mom - 1) / m2, nxt) * (nxt - cur[k]), torch.zeros_like(nxt))
                cur[k] = nxt
            size = torch.where(ok, size * 1.05, torch.where(mom <= 1, size * 0.5, size))
            mom, best = torch.where(ok, m2, torch.ones_like(mom)), torch.where(ok, f, best)
    f, gr = grad(cur)
    rel = float((sum((pre[k] * gr[k] ** 2).flatten(1).sum(1) for k in keys) / f).max())
    with torch.no_grad():
        return bits(forward(te_d, cur), yt), rel


def score_split(x, y, K, E, counts, train, ev):
    """Fit all transformations and models on train, returning eval bits by lambda."""
    order = np.concatenate([train, ev])
    offsets = np.r_[0, counts.cumsum()]
    embeddings = np.concatenate([E[offsets[i]:offsets[i + 1]] for i in order])
    sizes = counts[order]
    N, dev = len(train), x.device
    feats = build_sentence_features(embeddings, sizes, N, row_ids=order)
    docs = x[order] - x[train].mean(0)
    def centered(k):
        z = torch.as_tensor(feats[k], device=dev)
        return z - z[:N].mean(0)

    base = torch.cat([docs, centered("mean_s")], 1)
    mask = torch.ones(1, N, device=dev)
    def evaluate(a):
        W, residual = fit(a[:N], y[train], K, mask)
        return bits(logits(W[0], a[N:]), y[ev]), residual

    scores = {"base": evaluate(base)}
    for k in BLOCKS:
        z = centered(k)
        for b in BETAS[1:]:
            scores[k, b] = evaluate(torch.cat([base, b * z], 1))

    row = torch.as_tensor(np.repeat(np.arange(len(order)), sizes), device=dev)
    sentences = torch.as_tensor(embeddings, dtype=torch.float32, device=dev)
    inside = row < N
    sentences = sentences - sentences[inside].mean(0)
    tr = Pool(docs[:N], sentences[inside], row[inside])
    te = Pool(docs[N:], sentences[~inside], row[~inside] - N)
    scores["pairs_lr"] = train_learned_pairs(tr, te, y[train], y[ev], K, dev)
    return scores


def evaluate_task(x, y, K, E, counts, N):
    folds = stratified(y[:N].cpu().numpy())
    cv, residual = {}, {}
    for f in np.unique(folds):
        train, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        scores = score_split(x, y, K, E, counts, train, held)
        for key, (loss, r) in scores.items():
            cv[key] = cv.get(key, 0) + loss * (len(held) / N)
            residual[key] = max(residual.get(key, 0), r)
    test = score_split(x, y, K, E, counts, np.arange(N), np.arange(N, len(y)))

    def selected(key):
        j = int(cv[key].argmin())
        loss, r = test[key]
        param = float(PAIR_LAMBDAS[j]) if key == "pairs_lr" else j
        return [float(cv[key][j]), float(loss[j]), param, max(residual[key], r)]

    base = selected("base")
    result = {"base": base}
    for k in BLOCKS:
        block = result[k] = {}
        candidates = {0.0: base}
        for b in BETAS[1:]:
            candidates[b] = block[f"b={b}"] = selected((k, b))
        best = min(candidates, key=lambda b: candidates[b][0])
        block["cv"] = [*candidates[best][:2], best, max(v[3] for v in candidates.values())]
    lr = selected("pairs_lr")
    result["pairs_lr"] = {"raw": lr, "cv": min(base, lr, key=lambda v: v[0])}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        if not OUT.exists():
            ap.error(f"Run the fold-specific benchmark first to create {OUT.name}")
        return report(json.loads(OUT.read_text()))
    dev = "cuda"
    enc = Encoder(dev)
    torch.cuda.set_per_process_memory_fraction(12e9 / torch.cuda.get_device_properties(0).total_memory)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = a.tasks.split(",") if a.tasks else (DIR / "tasks.txt").read_text().split()
    todo = [n for n in names if (DIR / "bge_units" / f"{n}.npz").exists()
            and n != "ArxivClassification.v2" and n not in res]
    t0, last = time.time(), 0.0
    for i, n in enumerate(todo):
        t = ideas.Task(n, 0)
        if t.K < 2:
            continue
        d = json.load(open(TEXTS / f"{n}.json"))
        tr, va, te = split_index(t)
        order = np.concatenate([tr, va, te])
        T = d["tr"] + d["te"]
        S = [[s for p in paragraphs(T[r]) for s in sentences(p)] for r in order]
        counts = np.array([len(q) for q in S], dtype=np.int64)
        uniq = {}
        ix = [uniq.setdefault(s, len(uniq)) for q in S for s in q]
        E_np = embed_units(enc, list(uniq))[ix]

        x = torch.cat([t.xs, t.xv]).float().to(dev)
        xt = t.xt.float().to(dev)
        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        N, K = len(y), t.K
        task_res = evaluate_task(torch.cat([x, xt]), torch.cat([y, yt]), K, E_np, counts, N)
        torch.cuda.empty_cache()
        res[n] = task_res
        if time.time() - last >= 45 or i < 2 or i + 1 == len(todo):
            last = time.time()
            OUT.write_text(json.dumps(res))
            print(f"[{time.strftime('%T')}] {i + 1}/{len(todo)} {n} (N={N}, K={K}): "
                  f"base {task_res['base'][1]:.4f}  sym {task_res['pairs_sym']['cv'][1]:.4f}  "
                  f"lr {task_res['pairs_lr']['cv'][1]:.4f}  levy {task_res['levy']['cv'][1]:.4f}  "
                  f"leaky {task_res['leaky']['cv'][1]:.4f}  {(last - t0) / 60:.1f} min, "
                  f"left {(last - t0) / (i + 1) * (len(todo) - i - 1) / 60:.1f} min", flush=True)
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {"base": r["base"][1]}
        for k in BLOCKS:
            for sub in ("cv", "b=0.5", "b=1.0"):
                q[f"{k}:{sub}"] = r[k][sub][1]
        q["pairs_lr:raw"] = r["pairs_lr"]["raw"][1]
        q["pairs_lr:cv"] = r["pairs_lr"]["cv"][1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"\n{len(R)} tasks, base [x; mean_s] LR {np.mean([r['base'] for r in R.values()]):.4f} bits")
    for k in ("pairs_sym:cv", "pairs_sym:b=0.5", "pairs_diag:cv", "pairs_lr:raw", "pairs_lr:cv",
              "levy:cv", "levy:b=0.5", "levy_shuf:cv", "leaky:cv", "leaky:b=0.5", "leaky_shuf:cv"):
        line(f"  {k} − base", paired(R, k, "base"))
        line("    without Diversity", paired(R, k, "base", no))
    print("\n--- Paired vs Controls (CV) ---")
    for a, b in (("pairs_sym:cv", "pairs_diag:cv"), ("levy:cv", "levy_shuf:cv"), ("leaky:cv", "leaky_shuf:cv")):
        line(f"  {a} − {b}", paired(R, a, b))
        line("    without Diversity", paired(R, a, b, no))


if __name__ == "__main__":
    main()
