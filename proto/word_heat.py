"""Heat flow on the vocabulary (711): TF-IDF diffused between similar words.  Plan in idea_notes.md.
python3 word_heat.py  → results/word_heat.json and a report."""
import json
import math
import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

import ideas
from added_family import family, line, paired
from embed_windows import DIR, HERE, Encoder
from ideas_x import texts
from prior_bench import bits, fit, held_out, logits
from sentence_weights import stratified

TIMES, NEAR, SHARP = (0.0, 0.5, 1.0, 2.0, 4.0), 10, 20.0
OUT = HERE / "results" / "word_heat.json"


def walk(E, n_train):
    """Row-stochastic word → its NEAR nearest training words (not itself), weights softmax(SHARP·cos)."""
    rows, cols, val = [], [], []
    T = E[:n_train]
    for a in range(0, len(E), 2048):
        C = E[a:a + 2048] @ T.T
        i = torch.arange(len(C), device=E.device)
        own = i + a < n_train
        C[i[own], i[own] + a] = -2.0
        v, j = C.topk(min(NEAR, n_train - 1), 1)
        rows.append(np.repeat(np.arange(a, a + len(C)), j.shape[1]))
        cols.append(j.flatten().cpu().numpy())
        val.append(torch.softmax(SHARP * v, 1).flatten().cpu().numpy())
    return sp.csr_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), shape=(len(E), len(E)))


def powers(X, P, n_train, dev, terms=14):
    """X Pᵏ for k = 0 … terms − 1 on the training words (a step always lands on one), dense on the GPU."""
    Q = P[:, :n_train].T.tocsr()
    csr = lambda m: torch.sparse_csr_tensor(torch.as_tensor(m.indptr, dtype=torch.int64), torch.as_tensor(m.indices, dtype=torch.int64),
                                            torch.as_tensor(m.data, dtype=torch.float32), size=m.shape, device=dev)
    yield torch.as_tensor(X[:, :n_train].toarray(), dtype=torch.float32, device=dev)
    term = torch.as_tensor((X @ P[:, :n_train]).toarray(), dtype=torch.float32, device=dev)
    yield term
    inner = csr(Q[:, :n_train])
    for _ in range(terms - 2):
        term = (inner @ term.T).T
        yield term


def heats(X, P, n_train, times, dev):
    """X e^{−t} Σ tᵏ/k! Pᵏ for every t, rows of unit length."""
    out = [0.0] * len(times)
    for k, term in enumerate(powers(X, P, n_train, dev)):
        for i, t in enumerate(times):
            c = np.exp(-t) * t ** k / math.factorial(k)
            if c > 0:
                out[i] = out[i] + c * term
    return [torch.nn.functional.normalize(o, dim=1) for o in out]


def main():
    dev, enc, res, t0, last = "cuda", Encoder("cuda"), {}, time.time(), 0.0
    torch.cuda.set_per_process_memory_fraction(4e9 / torch.cuda.get_device_properties(0).total_memory)
    names = (DIR / "tasks.txt").read_text().split()
    for i, n in enumerate(names):
        t = ideas.Task(n, 0)
        if t.K < 2:
            continue
        ts, tv, tt = texts(t)
        tr = list(ts) + list(tv)
        vec = TfidfVectorizer(sublinear_tf=True, max_features=10000, token_pattern=r"(?u)\b\w+\b", dtype=np.float64)
        try:
            vec.fit(tr)
        except ValueError:
            continue
        known = vec.get_feature_names_out()
        both = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", max_features=5000).fit(tt).get_feature_names_out()
        new = [w for w in both if w not in vec.vocabulary_]
        full = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", vocabulary=[*known, *new], dtype=np.float64, use_idf=False, norm=None)
        idf = np.concatenate([vec.idf_, np.full(len(new), vec.idf_.max())])
        X = (full.fit_transform(tr + list(tt)) @ sp.diags(idf)).tocsr()
        ids = enc.tok([*known, *new], add_special_tokens=False, verbose=False)["input_ids"]
        E = torch.as_tensor(enc([q[:32] for q in ids], budget=4096), device=dev)
        E = torch.nn.functional.normalize(E - E[:len(known)].mean(0), dim=1)
        perm = np.random.default_rng(3).permutation(len(known))
        Ep = E.clone()
        Ep[:len(known)] = E[torch.as_tensor(perm, device=dev)]
        x = torch.cat([t.xs, t.xv]).float().to(dev)
        y, yt, xt, mu, N = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev), t.xt.float().to(dev), x.mean(0), len(tr)
        x, xt = x - mu, xt - mu
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        M = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(int(folds.max()) + 1)])
        out = {}
        for kind, P in (("heat", walk(E, len(known))), ("permuted", walk(Ep, len(known)))):
            times = TIMES if kind == "heat" else TIMES[1:]
            for time_, H in zip(times, heats(X, P, len(known), times, dev)):
                G, Gt = ((q @ H[:N].T).double() for q in (H[:N], H[N:]))
                g, U = torch.linalg.eigh(G)
                keep = g > 1e-8 * g[-1]
                R = U[:, keep] / torch.sqrt(g[keep])
                Z, Zt = (G @ R).float(), (Gt @ R).float()
                m = Z.mean(0)
                for where, (a, b) in (("alone", (Z - m, Zt - m)), ("joint", (torch.cat([x, Z - m], 1), torch.cat([xt, Zt - m], 1)))):
                    W, r = fit(a, y, t.K, M)
                    cv, te = bits(held_out(W[1:], a, folds), y), bits(logits(W[0], b), yt)
                    j = int(cv.argmin())
                    out[f"{where} {kind} {time_}"] = [float(cv[j]), float(te[j]), r]
        res[n] = out
        if time.time() - last >= 50 or i < 1 or i + 1 == len(names):
            last = time.time()
            print(f"[{time.strftime('%T')}] {i + 1}/{len(names)} {n}: {len(known)} + {len(new)} words, {(last - t0) / 60:.1f} min, "
                  f"left {(last - t0) / (i + 1) * (len(names) - i - 1) / 60:.0f} min", flush=True)
            OUT.write_text(json.dumps(res))
    OUT.write_text(json.dumps(res))
    report(res)


def report(res):
    R = {}
    for n, r in res.items():
        q = R[n] = {k: v[1] for k, v in r.items()}
        for where in ("alone", "joint"):
            zero = r[f"{where} heat 0.0"]
            for kind in ("heat", "permuted"):
                q[f"{where} {kind} by CV"] = min([zero] + [v for k, v in r.items() if k.startswith(f"{where} {kind}")], key=lambda v: v[0])[1]
    print(f"{len(R)} tasks, largest residual {max(v[2] for r in res.values() for v in r.values()):.1e}; t = 0: "
          + ", ".join(f"{w} {np.mean([r[f'{w} heat 0.0'] for r in R.values()]):.4f}" for w in ("alone", "joint")))
    for where in ("alone", "joint"):
        for k in [f"{where} heat {t}" for t in TIMES[1:]] + [f"{where} heat by CV", f"{where} permuted by CV"]:
            line(k + " − t = 0", paired(R, k, f"{where} heat 0.0"))
        line("    by CV, without Diversity", paired(R, f"{where} heat by CV", f"{where} heat 0.0", lambda t: "Diversity" not in family(t)))
        line("    heat − permuted, by CV", paired(R, f"{where} heat by CV", f"{where} permuted by CV"))


if __name__ == "__main__":
    main()
