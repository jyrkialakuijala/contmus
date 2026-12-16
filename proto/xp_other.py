"""Ideas outside classification:

  209  STS regression (STS Benchmark, MiniLM): Gaussian output, test bits = mean −log2 density
       (comparable between models, not to classification bits), and Spearman ρ.
         cos      s = α + β cos(u, v)
         ridge    ridge on pair features f = unit([u ⊙ v, |u − v|])
         ridge+R  ridge on f and 16 kernel readings of the stored scores (Nadaraya–Watson at
                  τ = the ladder on f, backoff to the mean score), α by validation
  220/240  streaming and ageing (TweetTopicSingle, ordered by date): prequential bits/label in
       blocks of 200, model refitted on all earlier rows; memory weights exp(−age/H) on the
       readings for H ∈ {∞, 2000, 500} rows; LR alone as the control.

    python3 xp_other.py sts|stream
"""
import json
import pathlib
import sys

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
import sslr                                                    # noqa: E402
from ideas import LADDER                                       # noqa: E402

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "xp"
LN2 = np.log(2.0)


def mini():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def gauss_bits(y, mu, sd):
    return float((0.5 * np.log(2 * np.pi * sd ** 2) + (y - mu) ** 2 / (2 * sd ** 2)).mean() / LN2)


def sts():
    from datasets import load_dataset
    from scipy.stats import spearmanr
    ds = load_dataset("mteb/stsbenchmark-sts")
    enc = mini()
    P = {}
    for sp in ("train", "validation", "test"):
        d = ds[sp]
        u = enc.encode(list(d["sentence1"]), normalize_embeddings=True, batch_size=64).astype(np.float64)
        v = enc.encode(list(d["sentence2"]), normalize_embeddings=True, batch_size=64).astype(np.float64)
        f = np.concatenate([u * v, np.abs(u - v)], 1)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        P[sp] = (torch.as_tensor(f), torch.as_tensor((u * v).sum(1)), torch.as_tensor(np.array(d["score"], float)))
    (fs, cs, ys), (fv, cv, yv), (ft, ct, yt) = P["train"], P["validation"], P["test"]
    res = {}

    def ridge(X, y, Xs, lam):
        A = X.T @ X + lam * torch.eye(X.shape[1])
        w = torch.linalg.solve(A, X.T @ (y - y.mean()))
        return lambda Z: Z @ w + y.mean()

    def evaluate(name, fit_pred):
        pv, pt = fit_pred
        sd = float((yv - pv).std())
        res[name] = {"bits": gauss_bits(yt.cpu().numpy(), pt.cpu().numpy(), sd),
                     "spearman": float(spearmanr(pt.cpu().numpy(), yt.cpu().numpy())[0]),
                     "val_bits": gauss_bits(yv.cpu().numpy(), pv.cpu().numpy(), sd)}

    X1 = lambda c: torch.stack([torch.ones_like(c), c], 1)
    b = torch.linalg.lstsq(X1(cs), ys[:, None]).solution[:, 0]
    evaluate("cos", (X1(cv) @ b, X1(ct) @ b))
    best = None
    for lam in (0.01, 0.1, 1.0, 10.0):
        f = ridge(fs, ys, None, lam)
        pv = f(fv)
        bv = float(((yv - pv) ** 2).mean())
        if best is None or bv < best[0]:
            best = (bv, lam, f)
    evaluate("ridge", (best[2](fv), best[2](ft)))
    res["ridge"]["lambda"] = best[1]

    def readings(fq, loo):
        D = (2 - 2 * fq @ fs.T).clamp_min(0)
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if loo:
                w.fill_diagonal_(0)
            out.append((w @ ys + 0.003 * ys.mean()) / (w.sum(1) + 0.003))
        return torch.stack(out, 1)
    Rs, Rv, Rt = readings(fs, True), readings(fv, False), readings(ft, False)
    best = None
    for lam in (0.01, 0.1, 1.0, 10.0):
        for s in (0.3, 1.0, 3.0):
            Xs_, Xv_, Xt_ = (torch.cat([f, s * (R - ys.mean()) / 5.0], 1) for f, R in ((fs, Rs), (fv, Rv), (ft, Rt)))
            f = ridge(Xs_, ys, None, lam)
            bv = float(((yv - f(Xv_)) ** 2).mean())
            if best is None or bv < best[0]:
                best = (bv, (lam, s), f, Xv_, Xt_)
    evaluate("ridge+readings", (best[2](best[3]), best[2](best[4])))
    res["ridge+readings"]["lambda_s"] = best[1]
    json.dump(res, open(OUT / "209_sts.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def stream():
    import mteb
    t = mteb.get_task("TweetTopicSingleClassification.v2")
    t.load_data()
    ds = t.dataset["default"] if "default" in t.dataset else t.dataset
    rows = []
    for sp in ds.values():
        if "date" in sp.column_names:
            rows += list(zip(sp["date"], sp["text"], sp["label"]))
    rows.sort(key=lambda r: r[0])
    texts = [r[1] for r in rows]
    _, y = np.unique([str(r[2]) for r in rows], return_inverse=True)
    x = torch.as_tensor(mini().encode(texts, normalize_embeddings=True, batch_size=64)).double()
    y = torch.as_tensor(y)
    K = int(y.max()) + 1
    B, start = 200, 600
    res = {"n": len(y), "K": K, "dates": [str(rows[0][0]), str(rows[-1][0])]}
    for H in (None, 2000, 500):
        tot, cnt, tot_lr = 0.0, 0, 0.0
        for s in range(start, len(y), B):
            xs, ys = x[:s], y[:s]
            xq, yq = x[s:s + B], y[s:s + B]
            Ys = torch.nn.functional.one_hot(ys, K).double()
            age = (s - torch.arange(s)).double()
            wa = torch.ones(s) if H is None else torch.exp(-age / H)
            prior = (Ys.sum(0) + 0.5) / (s + 0.5 * K)

            def R(xx, loo):
                D = (2 - 2 * xx @ xs.T).clamp_min(0)
                out = []
                for tau in LADDER:
                    w = torch.exp(-D / tau) * wa[None]
                    if loo:
                        w.fill_diagonal_(0)
                    out.append(torch.log(((w @ Ys + 0.003 * prior) / (w.sum(1, keepdim=True) + 0.003)).clamp_min(1e-12)))
                return torch.stack(out, 2)
            m = sslr.fit(xs, ys, R(xs, True), [(1.0, 0.1, 1.5)], False, K, coef="shared")
            tot += sslr.score(m, xq, R(xq, False), yq, False)[0][0] * len(yq)
            if H is None:
                lr = sslr.fit(xs, ys, None, [(1.0, None, 0.0)], False, K)
                tot_lr += sslr.score(lr, xq, None, yq, False)[0][0] * len(yq)
            cnt += len(yq)
        res[f"readings_H={H}"] = tot / cnt
        if H is None:
            res["lr"] = tot_lr / cnt
        print(res, flush=True)
    json.dump(res, open(OUT / "220_stream.json", "w"), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    {"sts": sts, "stream": stream}[sys.argv[1]]()
