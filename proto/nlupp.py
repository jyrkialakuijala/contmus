"""NLU++ multi-label intents (PolyAI task-specific-datasets, same collection as
Banking77) with the stored-sample model, on frozen sentence embeddings.

Every training utterance is a key; its value is the multi-hot vector of its
intents. Each intent is predicted as an independent yes/no outcome from soft
counts with backoff to the intent's training frequency:

    p_j(k | x) = (Σ_i e^{−d_i/τ_j} [k ∈ y_i] + a·π_k) / (Σ_i e^{−d_i/τ_j} + a)

Levels are mixed with weights c (Σ c = 1), either linearly in probability or
in log space for both outcomes, i.e. in logit space:
    logit p(k | x) = Σ_j c_j · logit p_j(k | x)

Score: code length of the whole intent set, Σ_k −log2 p(y_k | x), in bits per
utterance, and micro-F1 at threshold 0.5. Protocol of the NLU++ paper:
"mid" trains on folds (2i, 2i+1) and tests on the other 18; "large" tests on
folds (2i, 2i+1) and trains on the other 18. A quarter of the training data
is held out to choose the temperature (models store and train on the rest).

    python3 nlupp.py banking mid --runs 10
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

DIR = pathlib.Path(__file__).parent / "cache" / "nlupp"
LOG2 = np.log(2.0)
LADDER = 0.005 * 2.0 ** (np.arange(16) / 2.0)          # 0.005 … 0.905


def load(domain, encoder):
    folds = [json.load(open(DIR / domain / f"fold{i}.json")) for i in range(20)]
    intents = sorted({k for f in folds for e in f for k in e.get("intents", [])})
    col = {k: j for j, k in enumerate(intents)}
    cache = DIR / f"{domain}_{encoder.split('/')[-1]}.npz"
    if not cache.exists():
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(encoder, device="cuda")
        texts = [e["text"] for f in folds for e in f]
        np.savez_compressed(cache, x=enc.encode(texts, batch_size=64, normalize_embeddings=True,
                                                convert_to_numpy=True).astype(np.float64))
    x = np.load(cache)["x"]
    y = np.zeros((len(x), len(intents)))
    fold = np.zeros(len(x), dtype=int)
    i = 0
    for fi, f in enumerate(folds):
        for e in f:
            for k in e.get("intents", []):
                y[i, col[k]] = 1.0
            fold[i] = fi
            i += 1
    return x, y, fold, intents


class MultiLabel(torch.nn.Module):
    def __init__(self, x, y, taus, weights=None, signed=True, mix="log", base=0,
                 learn_metric=True, iso=False):
        super().__init__()
        self.X, self.Y = torch.tensor(x), torch.tensor(y)
        n = len(y)
        self.register_buffer("prior", (self.Y.sum(0) + 0.5) / (n + 1.0))
        self.taus = torch.tensor(np.asarray(taus, dtype=np.float64))
        self.log_scale = torch.nn.Parameter(torch.zeros(1 if iso else x.shape[1]),
                                            requires_grad=learn_metric)
        self.log_a = torch.nn.Parameter(torch.tensor(-2.0))
        self.fixed = None if weights is None else torch.tensor(weights, dtype=torch.float64)
        L = len(taus)
        u = torch.zeros(L)
        u[base] = 1.0 if signed else 4.0
        self.u = torch.nn.Parameter(u, requires_grad=weights is None and L > 1)
        self.signed, self.mix, self.L = signed, mix, L

    def weights(self):
        if self.fixed is not None:
            return self.fixed
        if self.L == 1:
            return torch.ones(1)
        if self.signed:
            return 1.0 / self.L + self.u - self.u.mean()
        return torch.softmax(self.u, 0)

    def forward(self, xq, self_idx=None):
        s = torch.exp(self.log_scale)
        s = s / torch.sqrt((s * s).mean())
        q, k = xq * s, self.X * s
        d = ((q * q).sum(1)[:, None] + (k * k).sum(1)[None] - 2.0 * q @ k.T).clamp_min(0.0)
        a = torch.exp(self.log_a)
        c = self.weights()
        z = 0.0
        for j in range(self.L):
            if not self.u.requires_grad and float(c[j]) == 0.0:
                continue
            w = torch.exp(-d / self.taus[j])
            if self_idx is not None:
                w = w.clone()
                w[torch.arange(len(xq)), self_idx] = 0.0
            p = ((w @ self.Y + a * self.prior) / (w.sum(1, keepdim=True) + a)).clamp(1e-9, 1 - 1e-9)
            z = z + c[j] * (torch.log(p) - torch.log1p(-p) if self.mix == "log" else p)
        if self.mix == "log":
            return torch.sigmoid(z)
        return z.clamp(1e-6, 1 - 1e-6)


def code_bits(p, y):
    return -(y * torch.log2(p) + (1 - y) * torch.log2(1 - p)).sum(1)


def fit(x, y, taus, steps=300, lr=0.05, seed=0, neg_penalty=0.0, **kw):
    torch.manual_seed(seed)
    m = MultiLabel(x, y, taus, **kw)
    groups = [{"params": [p for p in (m.log_scale, m.log_a) if p.requires_grad], "lr": lr}]
    if m.u.requires_grad:
        groups.append({"params": [m.u], "lr": lr * 0.1})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    idx = torch.arange(len(y))
    for _ in range(steps):
        opt.zero_grad()
        loss = code_bits(m(m.X, self_idx=idx), m.Y).mean()
        neg = (m.weights().clamp_max(0.0) ** 2).sum() if m.u.requires_grad else 0.0
        (loss + neg_penalty * neg).backward()
        opt.step()
        sched.step()
    return m


@torch.no_grad()
def evaluate(p, y):
    p, y = torch.as_tensor(p), torch.as_tensor(y)
    bits = code_bits(p, y).mean().item()
    pred = (p >= 0.5).double()
    tp = (pred * y).sum().item()
    f1 = 2 * tp / max(pred.sum().item() + y.sum().item(), 1.0)
    return bits, f1


def logistic(x, y, xv, xt, C):
    from sklearn.linear_model import LogisticRegression
    n = len(y)
    pv, pt = np.zeros((len(xv), y.shape[1])), np.zeros((len(xt), y.shape[1]))
    for k in range(y.shape[1]):
        if y[:, k].min() == y[:, k].max():      # never (or always) seen: smoothed frequency
            pv[:, k] = pt[:, k] = (y[:, k].sum() + 0.5) / (n + 1.0)
            continue
        clf = LogisticRegression(C=C, max_iter=2000).fit(x, y[:, k])
        pv[:, k], pt[:, k] = clf.predict_proba(xv)[:, 1], clf.predict_proba(xt)[:, 1]
    return np.clip(pv, 1e-6, 1 - 1e-6), np.clip(pt, 1e-6, 1 - 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["banking", "hotels"])
    ap.add_argument("regime", choices=["mid", "large"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--encoder", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--grid", type=int, default=14)
    args = ap.parse_args()
    torch.set_num_threads(2)
    x, y, fold, intents = load(args.domain, args.encoder)
    torch.set_default_device("cuda")
    grid = [float(t) for t in LADDER[:args.grid]]
    bases = [1, 3, 5, 7, 9, 11]                   # ladder start levels: 0.007 … 0.226
    print(f"NLU++ {args.domain}, {args.regime}: {len(x)} utterances, {len(intents)} intents, "
          f"encoder {args.encoder}", flush=True)

    def setting_list():
        out = [("prior only", g, dict(taus=[g], weights=[1.0], learn_metric=False)) for g in grid[:1]]
        for t in grid:
            out += [("one temperature, backoff only", t, dict(taus=[t], weights=[1.0], iso=True)),
                    ("one temperature, metric", t, dict(taus=[t], weights=[1.0])),
                    ("two temperatures, log, learned", t, dict(taus=[t, 2 * t], mix="log")),
                    ("two temps, log, no metric", t, dict(taus=[t, 2 * t], mix="log", iso=True))]
        for b in bases:
            L = dict(taus=LADDER, base=b, steps=600)
            out += [("ladder16 signed, lin", LADDER[b], dict(L, mix="lin")),
                    ("ladder16 signed, log", LADDER[b], dict(L, mix="log")),
                    ("ladder16 signed, log, λ=1", LADDER[b], dict(L, mix="log", neg_penalty=1.0)),
                    ("ladder16 positive, log", LADDER[b], dict(L, mix="log", signed=False)),
                    ("ladder16 signed, log, no metric", LADDER[b], dict(L, mix="log", iso=True)),
                    ("ladder16 signed, log, λ=1, no metric", LADDER[b],
                     dict(L, mix="log", neg_penalty=1.0, iso=True))]
        return out

    res = {}           # name -> list over runs of (bits, f1, chosen setting)
    for r in range(args.runs):
        t0 = time.time()
        pair = np.isin(fold, [2 * r, 2 * r + 1])
        tr, te = (pair, ~pair) if args.regime == "mid" else (~pair, pair)
        itr = np.flatnonzero(tr)
        perm = np.random.default_rng(31_000 + r).permutation(itr)
        nv = len(perm) // 4
        iv, it = perm[:nv], perm[nv:]
        xs, ys, xv, yv, xt, yt = x[it], y[it], x[iv], y[iv], x[te], y[te]
        cand = {}
        for C in (1.0, 10.0, 100.0, 1000.0):
            pv, pt = logistic(xs, ys, xv, xt, C)
            cand.setdefault("logistic regression", []).append(
                (evaluate(pv, yv)[0], evaluate(pt, yt), C))
        for name, setting, kw in setting_list():
            steps = kw.pop("steps", 300)
            m = fit(xs, ys, seed=r, steps=steps, **kw)
            with torch.no_grad():
                vb = evaluate(m(torch.tensor(xv)), torch.tensor(yv))[0]
                tb = evaluate(m(torch.tensor(xt)), torch.tensor(yt))
            cand.setdefault(name, []).append((vb, tb, setting))
        for name, c in cand.items():
            vb, (b, f1), setting = min(c, key=lambda t: t[0])
            res.setdefault(name, []).append((b, f1, setting))
        print(f"  run {r}: {len(it)} stored + {len(iv)} validation, {len(xt)} test, "
              f"{time.time() - t0:.0f}s", flush=True)

    ref = np.array([b for b, _, _ in res["one temperature, metric"]])
    print(f"\n{args.domain} {args.regime}, {args.runs} runs; chosen on validation\n")
    print(f"{'model':<38}{'bits/utterance':>18}{'micro-F1':>10}{'vs one temp.':>20}   chosen")
    for name, v in res.items():
        b = np.array([t[0] for t in v]); f = np.array([t[1] for t in v])
        dd = b - ref
        print(f"{name:<38}{b.mean():>10.3f} ± {b.std() / np.sqrt(len(b)):.3f}{100 * f.mean():>9.1f}%"
              f"{dd.mean():>+11.3f} ± {dd.std() / np.sqrt(len(dd)):.3f}   "
              + " ".join(f"{t[2]:g}" for t in v))


if __name__ == "__main__":
    main()
