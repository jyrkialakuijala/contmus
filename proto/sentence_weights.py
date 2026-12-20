"""Which weights should the first and the last sentence of a paragraph have, and does a question help?

    python3 sentence_weights.py [--split 0] [--tasks A,B]

Plain multinomial LR on weighted sentence means of BGE embeddings (no text features), so that a
wide sweep is affordable. Bits come from 5-fold CV on the training rows (for choosing) and from the
test rows (for reporting). Configurations, saved per task in results/sentence_weights/:
  full            the task's own embedding of the whole text
  p_<a>_<b>       paragraph = weighted sentence mean, first × a, last × b, others × 1; text = mean
                  of its paragraphs
  t_<a>_<b>       the same with the whole text as one paragraph
  qi_<β>          sentence weight softmax(β cos(sentence, q)), q = mean of the text's own question
                  sentences (texts without one: equal weights)
  qd_<β>          q = the description of the task (LegalBench only)
  qx_<β>          control: the description of another LegalBench task
A paragraph of one sentence is that sentence; one with zero total weight gets equal weights."""
import argparse
import json
import re
import time

import numpy as np
import torch

import ideas
from embed_units import embed_units
from embed_windows import DIR, HERE, TEXTS, Encoder
from ideas_x import split_index
from text_units import paragraphs, sentences

GRID = (0, 0.5, 1, 2, 3, 5)
BETAS = (3, 10, 20, 40)
LAMBDAS = np.logspace(-5, -1.5, 8)
OUT = HERE / "results" / "sentence_weights"


def question_of(task):
    import mteb
    d = mteb.get_task(task).metadata.description
    m = re.search(r"(?:must determine|determine|classify|coding criteria:)\s+(.*)", d, re.S)
    return (m.group(1) if m else d).strip()[:600]


def segment_mean(E, w, seg, n):
    """Weighted means of rows E by segment, unit length; zero total weight → equal weights."""
    tot = torch.zeros(n, device=E.device).index_add_(0, seg, w)
    w = torch.where(tot[seg] > 1e-9, w, torch.ones_like(w))
    return torch.nn.functional.normalize(torch.zeros(n, E.shape[1], device=E.device).index_add_(0, seg, E * w[:, None]), dim=1)


def edge_weights(seg, a, b):
    """First sentence of every segment × a, last × b (a segment of one sentence: 1)."""
    first = torch.ones_like(seg, dtype=torch.bool)
    first[1:] = seg[1:] != seg[:-1]
    last = torch.ones_like(first)
    last[:-1] = first[1:]
    w = torch.ones(len(seg), device=seg.device)
    w[first], w[last] = a, b
    w[first & last] = 1.0
    return w


def lr_bits(x, y, K, xt, yt, folds, steps=150):
    """(CV bits at the best λ, test bits at that λ, λ, residual) of LR with an unpenalized bias.

    All folds and λ at once: accelerated gradient, preconditioned in the eigenbasis of the
    covariance of x by the bound H ⪯ C/2 + λ, with adaptive restart."""
    mu = x.mean(0)
    x, xt = x - mu, xt - mu
    e, V = torch.linalg.eigh(x.T @ x / len(x))
    one = lambda z: torch.cat([z @ V, torch.ones(len(z), 1, device=z.device)], 1)
    x, xt = one(x), one(xt)
    e = torch.cat([e.clamp(min=0), torch.ones(1, device=x.device)])
    F = int(folds.max()) + 1
    M = torch.stack([(folds != f).float() for f in range(F)] + [torch.ones(len(y), device=x.device)])
    lam = torch.tensor(LAMBDAS, dtype=x.dtype, device=x.device)
    L = len(lam)
    M = (M / M.sum(1, keepdim=True)).repeat_interleave(L, 0)                # (problems, rows)
    reg = lam.repeat(F + 1)[:, None] * torch.cat([torch.ones(len(e) - 1, device=x.device), torch.zeros(1, device=x.device)])
    P = 1 / (0.5 * e * F / (F - 1) + reg + 1e-9)                            # (problems, d)
    Y = torch.nn.functional.one_hot(y, K).to(x.dtype)
    W = torch.zeros(len(M), x.shape[1], K, device=x.device)
    Q, t = W.clone(), torch.ones(len(M), device=x.device)
    for _ in range(steps):
        R = (torch.softmax(x @ Q, -1) - Y) * M[:, :, None]
        G = x.T @ R + reg[:, :, None] * Q
        N = Q - P[:, :, None] * G
        back = (G * (N - W)).sum((1, 2)) > 0
        t = torch.where(back, torch.ones_like(t), t)
        t2 = (1 + torch.sqrt(1 + 4 * t * t)) / 2
        Q = N + ((t - 1) / t2)[:, None, None] * (N - W)
        W, t = N, t2
    G = x.T @ ((torch.softmax(x @ W, -1) - Y) * M[:, :, None]) + reg[:, :, None] * W
    res = float((P[:, :, None] * G * G).sum((1, 2)).max())                  # bound on 2 × the suboptimality
    ll = torch.log_softmax(x @ W[:F * L], -1).gather(2, y[None, :, None].expand(F * L, -1, 1))[..., 0].view(F, L, -1)
    held = torch.stack([folds == f for f in range(F)])[:, None]
    cv = -(ll * held).sum((0, 2)) / len(y) / np.log(2)
    i = int(cv.argmin())
    te = -torch.log_softmax(xt @ W[F * L + i], -1).gather(1, yt[:, None]).mean() / np.log(2)
    return float(cv[i]), float(te), float(lam[i]), res


def stratified(y, F=5):
    f = np.empty(len(y), int)
    g = np.random.default_rng(11)
    start = 0
    for c in np.unique(y):
        r = g.permutation(np.flatnonzero(y == c))
        f[r] = (start + np.arange(len(r))) % F
        start += len(r)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--tasks")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = a.device
    names = a.tasks.split(",") if a.tasks else (DIR / "tasks.txt").read_text().split()
    names = [n for n in names if (DIR / "bge_units" / f"{n}.npz").exists()]
    legal = [n for n in (DIR / "tasks.txt").read_text().split() if "LegalBench" in n]
    asks = {n: question_of(n) for n in legal}
    enc, t0, last = Encoder(dev), time.time(), 0.0
    for k, n in enumerate(names):
        path = OUT / f"{n}_s{a.split}.json"
        if path.exists():
            continue
        d, t = json.load(open(TEXTS / f"{n}.json")), ideas.Task(n, a.split)
        S = [[sentences(p) for p in paragraphs(q)] for q in d["tr"] + d["te"]]
        flat = [(r, s) for r, q in enumerate(S) for p in q for s in p]
        if len(flat) > 600_000:                        # arXiv papers: 4 GB of embeddings
            print(f"skipped: {n}, {len(flat)} sentences", flush=True)
            continue
        sd = dev if len(flat) < 150_000 else "cpu"     # GPU memory is capped at 2 GB
        row = torch.tensor([r for r, _ in flat], device=sd)
        par = torch.tensor([j for j, p in enumerate(p for q in S for p in q) for _ in p], device=sd)
        par_row = torch.tensor([r for r, q in enumerate(S) for _ in q], device=sd)
        uniq = {}
        ix = [uniq.setdefault(s, len(uniq)) for _, s in flat]
        E = torch.as_tensor(embed_units(enc, list(uniq)), device=sd)[ix]
        n_rows, n_par = len(S), len(par_row)
        tr, va, te = split_index(t)
        tr = np.concatenate([tr, va])
        full = torch.empty(n_rows, 768)
        full[tr], full[te] = torch.cat([t.xs, t.xv]).float(), t.xt.float()

        conf = {"full": lambda: full.to(sd)}
        for u in GRID:
            for v in GRID:
                conf[f"p_{u}_{v}"] = lambda u=u, v=v: segment_mean(
                    segment_mean(E, edge_weights(par, u, v), par, n_par), torch.ones(n_par, device=sd), par_row, n_rows)
                conf[f"t_{u}_{v}"] = lambda u=u, v=v: segment_mean(E, edge_weights(row, u, v), row, n_rows)

        def asked(q, beta):                            # q: (rows, d), unit length or zero
            return lambda: segment_mean(E, torch.exp(beta * ((E * q[row]).sum(1) - 1)), row, n_rows)

        isq = torch.tensor([s.rstrip("\"') ").endswith("?") for _, s in flat], device=sd)
        has_q = torch.zeros(n_rows, device=sd).index_add_(0, row, isq.float()) > 0
        if float(has_q.float().mean()) >= 0.3:
            q = torch.zeros(n_rows, 768, device=sd).index_add_(0, row, E * isq[:, None])
            q = torch.nn.functional.normalize(q, dim=1)
            conf |= {f"qi_{b}": asked(q, b) for b in BETAS}
        if n in asks:
            group = re.sub(r"\d|LegalBench.*", "", n)[:6]
            others = [m for m in legal if not m.startswith(group)]
            o = others[legal.index(n) % len(others)]   # a task of another group
            v = torch.as_tensor(embed_units(enc, [asks[n], asks[o]]), device=sd)
            for c, z in (("qd", v[0]), ("qx", v[1])):
                conf |= {f"{c}_{b}": asked(z.expand(n_rows, -1), b) for b in BETAS}
        ys, yt = torch.cat([t.ys, t.yv]).to(dev).long(), t.yt.to(dev).long()
        folds = torch.as_tensor(stratified(ys.cpu().numpy()), device=dev)
        res = {}
        for c, f in conf.items():
            x = f().float().to(dev)
            res[c] = lr_bits(x[tr], ys, t.K, x[te], yt, folds)
        size = np.bincount(par.cpu().numpy())
        path.write_text(json.dumps({"task": n, "K": t.K, "N": len(ys), "three": float(np.mean([any(len(p) >= 3 for p in q) for q in S])),
                                    "sentences": float(np.mean([sum(map(len, q)) for q in S])), "paragraph": float(size.mean()),
                                    "question": float(has_q.float().mean()), "ask": asks.get(n), "res": res}))
        if time.time() - last >= 55 or k < 2 or k + 1 == len(names):
            last = time.time()
            print(f"[{time.strftime('%T')}] {k + 1}/{len(names)} {n}: full {res['full'][1]:.4f} equal {res['p_1_1'][1]:.4f}, residual "
                  f"{max(r[3] for r in res.values()):.1e}, {(last - t0) / 60:.1f} min, left {(last - t0) / (k + 1) * (len(names) - k - 1) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
