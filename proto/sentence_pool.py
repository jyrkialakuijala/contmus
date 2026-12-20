"""LR on the whole text and its sentences: soft OR (701) and a learned question (703).
Plan in idea_notes.md.   python3 sentence_pool.py [--split 0] [--tasks A,B] [--report]

logit = b + w·x + pool_i(v·s_i), (λ/2)(|w|² + |v|²), x and s_i centred BGE embeddings.
results/sentence_pool/<task>_s<split>.json: {variant: [CV bits, test bits, λ, relative gradient]}."""
import argparse
import json
import time

import numpy as np
import torch

import ideas
from embed_units import embed_units
from embed_windows import DIR, HERE, TEXTS, Encoder
from ideas_x import split_index
from sentence_weights import question_of, stratified
from text_units import paragraphs, sentences

LAMBDAS = np.logspace(-4.5, -2, 6)
TAUS = (4.0, 2.0, 1.0, 0.5, 0.25)
LQ = (1e-4, 1e-3, 1e-2)
OUT = HERE / "results" / "sentence_pool"


class Pool:
    """Rows of one task: x (n, d), sentences E (m, d) with their row; everything in eigenbases."""

    def __init__(self, x, E, row):
        self.x, self.E, self.row, self.n = x, E, row, len(x)
        self.size = torch.bincount(row, minlength=self.n).to(x.dtype)

    def mean(self, v):                                  # (…, m, k) → (…, n, k)
        out = torch.zeros(*v.shape[:-2], self.n, v.shape[-1], device=v.device, dtype=v.dtype)
        return out.index_add(-2, self.row, v) / self.size[:, None]

    def smooth_max(self, v, tau):                       # τ log mean exp(v/τ), (P, m, K) → (P, n, K)
        idx = self.row[None, :, None].expand_as(v)
        top = torch.full((v.shape[0], self.n, v.shape[2]), -torch.inf, device=v.device).scatter_reduce(1, idx, v.detach(), "amax")
        return top + tau * torch.log(self.mean(torch.exp((v - top[:, self.row]) / tau)).clamp(min=1e-30))

    def attend(self, v, a):                             # softmax(a) within a text, a (P, m), v (P, m, K)
        top = torch.full((a.shape[0], self.n), -torch.inf, device=a.device).scatter_reduce(1, self.row.expand_as(a), a.detach(), "amax")
        w = torch.exp(a - top[:, self.row])
        tot = torch.zeros(a.shape[0], self.n, device=a.device).index_add(1, self.row, w)
        return torch.zeros(v.shape[0], self.n, v.shape[2], device=v.device).index_add(1, self.row, v * (w / tot[:, self.row])[:, :, None])


def forward(d, th, tau, ask):
    z = d.x @ th["w"] + th["b"][:, None]
    v = d.E @ th["v"]
    if ask:
        return z + d.attend(v, th["q"] @ d.E.T)
    return z + (d.mean(v) if tau is None else d.smooth_max(v, tau))


def train(d, y, M, lam, th, pre, tau=None, lq=None, q0=None, steps=250):
    """Accelerated preconditioned gradient for all problems (rows of M) at once; every problem has its
    own step, halved with a restart whenever its objective rises. Returns parameters and the relative gradient."""
    ask = lq is not None
    keys = [k for k in th if k != "q" or ask]
    P = len(M)
    shape = lambda s, p: s.view(-1, *[1] * (p.dim() - 1))

    def value(t):
        ll = torch.log_softmax(forward(d, t, tau, ask), -1).gather(2, y.expand(P, -1)[..., None])[..., 0]
        f = -(ll * M).sum(1) + lam / 2 * ((t["w"] ** 2).sum((1, 2)) + (t["v"] ** 2).sum((1, 2)))
        return f + lq / 2 * ((t["q"] - q0) ** 2).sum(1) if ask else f

    def grad(t):
        t = {k: v.detach().requires_grad_(k in keys) for k, v in t.items()}
        f = value(t)
        return f.detach(), dict(zip(keys, torch.autograd.grad(f.sum(), [t[k] for k in keys])))

    size = torch.ones(P, device=y.device)
    cur, look, mom = dict(th), dict(th), torch.ones(P, device=y.device)
    with torch.no_grad():
        best = value(cur)
    for _ in range(steps):
        _, g = grad(look)
        with torch.no_grad():
            new = {k: look[k] - shape(size, look[k]) * pre[k] * g[k] if k in g else look[k] for k in look}
            f = value(new)
            ok = f <= best + 1e-7 * best.abs()
            m2 = (1 + torch.sqrt(1 + 4 * mom ** 2)) / 2
            for k in look:
                o = shape(ok, new[k])
                nxt = torch.where(o, new[k], cur[k])
                look[k] = nxt + torch.where(o, shape((mom - 1) / m2, nxt) * (nxt - cur[k]), torch.zeros_like(nxt))
                cur[k] = nxt
            # a rejected look-ahead restarts from the last accepted point; from there a rejection means a too long step
            size = torch.where(ok, size * 1.05, torch.where(mom <= 1, size * 0.5, size))
            mom, best = torch.where(ok, m2, torch.ones_like(mom)), torch.where(ok, f, best)
    f, g = grad(cur)
    rel = sum((pre[k] * g[k] ** 2).flatten(1).sum(1) for k in g) / f
    return cur, float(rel.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--tasks")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.split)
    dev = "cuda"
    OUT.mkdir(exist_ok=True)
    enc = Encoder(dev)
    torch.cuda.set_per_process_memory_fraction(5e9 / torch.cuda.get_device_properties(0).total_memory)
    names = a.tasks.split(",") if a.tasks else (DIR / "tasks.txt").read_text().split()
    names = [n for n in names if (DIR / "bge_units" / f"{n}.npz").exists() and n != "ArxivClassification.v2"
             and not (OUT / f"{n}_s{a.split}.json").exists()]
    t0, last = time.time(), 0.0
    for i, n in enumerate(names):
        t, d = ideas.Task(n, a.split), json.load(open(TEXTS / f"{n}.json"))
        tr, va, te = split_index(t)
        order = np.concatenate([tr, va, te])
        T = d["tr"] + d["te"]
        S = [[s for p in paragraphs(T[r]) for s in sentences(p)] for r in order]
        uniq = {}
        ix = [uniq.setdefault(s, len(uniq)) for q in S for s in q]
        E = torch.as_tensor(embed_units(enc, list(uniq)), device=dev)[ix]
        row = torch.tensor([r for r, q in enumerate(S) for _ in q], device=dev)
        x = torch.cat([t.xs, t.xv, t.xt]).float().to(dev)
        y, yt = torch.cat([t.ys, t.yv]).long().to(dev), t.yt.long().to(dev)
        N, K = len(y), t.K
        inside = row < N
        mu, ms = x[:N].mean(0), E[inside].mean(0)
        x, E = x - mu, E - ms
        train_d, test_d = Pool(x[:N], E[inside], row[inside]), Pool(x[N:], E[~inside], row[~inside] - N)
        ex, Vx = torch.linalg.eigh(x[:N].T @ x[:N] / N)
        W1 = (1 / train_d.size[train_d.row])[:, None] * train_d.E / N
        es, Vs = torch.linalg.eigh(train_d.E.T @ W1)    # texts weigh the same, whatever their length
        for q in (train_d, test_d):
            q.x, q.E = q.x @ Vx, q.E @ Vs
        folds = torch.as_tensor(stratified(y.cpu().numpy()), device=dev)
        F, L = int(folds.max()) + 1, len(LAMBDAS)
        M = torch.stack([torch.ones(N, device=dev)] + [(folds != f).float() for f in range(F)])
        M = (M / M.sum(1, keepdim=True)).repeat_interleave(L, 0)
        lam = torch.tensor(LAMBDAS, dtype=torch.float32, device=dev).repeat(F + 1)
        P = len(M)
        pre = {"w": 1 / (1.25 * ex.clamp(min=0) + lam[:, None])[:, :, None], "v": 1 / (1.25 * es.clamp(min=0) + lam[:, None])[:, :, None],
               "b": torch.ones(P, 1, device=dev)}
        start = {"w": torch.zeros(P, 768, K, device=dev), "v": torch.zeros(P, 768, K, device=dev), "b": torch.zeros(P, K, device=dev),
                 "q": torch.zeros(P, 768, device=dev)}
        res = {}

        def score(name, th, rel, tau=None, ask=False):
            with torch.no_grad():
                Z, Zt = torch.log_softmax(forward(train_d, th, tau, ask), -1), torch.log_softmax(forward(test_d, th, tau, ask), -1)
            ll = Z.gather(2, y.expand(P, -1)[..., None])[..., 0].view(F + 1, L, N)
            cv = -torch.stack([ll[f + 1][:, folds == f].sum(1) for f in range(F)]).sum(0) / N / np.log(2)
            j = int(cv.argmin())
            test = float(-Zt[j].gather(1, yt[:, None]).mean() / np.log(2))
            res[name] = [float(cv[j]), test, float(LAMBDAS[j]), rel]

        base, rel = train(train_d, y, M, lam, start, pre)
        score("mean", base, rel)
        th = base
        for tau in TAUS:                                # from the mean towards the maximum, warm starts
            th, rel = train(train_d, y, M, lam, th, pre, tau=tau, steps=150)
            score(f"or {tau}", th, rel, tau)
        asks = {"learned": torch.zeros(768, device=dev)}
        if "LegalBench" in n:
            v = torch.as_tensor(embed_units(enc, [question_of(n)]), device=dev)[0]
            asks["question"] = 10 * (v @ Vs)            # β = 10, the best strength so far
            res["question fixed"] = None
        for k, q0 in asks.items():
            for lq in LQ:
                p2 = pre | {"q": 1 / (es.clamp(min=0) + lq).expand(P, -1)}
                g = np.random.default_rng(5)            # v ≠ 0 from the mean fit, so q = 0 is not stationary
                th = base | {"q": q0.expand(P, -1).clone() + 1e-3 * torch.as_tensor(g.normal(size=768), dtype=torch.float32, device=dev)}
                th, rel = train(train_d, y, M, lam, th, p2, lq=lq, q0=q0, steps=200)
                score(f"{k} {lq}", th, rel, ask=True)
        if "question" in asks:                          # control: the question is not learned
            p2 = pre | {"q": torch.zeros(P, 768, device=dev)}
            th, rel = train(train_d, y, M, lam, base | {"q": asks["question"].expand(P, -1).clone()}, p2, lq=1.0, q0=asks["question"], steps=200)
            score("question fixed", th, rel, ask=True)
        (OUT / f"{n}_s{a.split}.json").write_text(json.dumps(res))
        if time.time() - last >= 50 or i < 2 or i + 1 == len(names):
            last = time.time()
            print(f"[{time.strftime('%T')}] {i + 1}/{len(names)} {n} K={K} N={N}: mean {res['mean'][1]:.4f}, relative gradient "
                  f"{max(r[3] for r in res.values()):.1e}, {(last - t0) / 60:.1f} min, left {(last - t0) / (i + 1) * (len(names) - i - 1) / 60:.0f} min", flush=True)


def report(split):
    from added_family import family, line, paired
    R, D = {}, {}
    for f in sorted(OUT.glob(f"*_s{split}.json")):
        r = D[f.name[:-len("_s0.json")]] = json.load(open(f))
        q = R[f.name[:-len("_s0.json")]] = {k: v[1] for k, v in r.items()}
        for name, pre in (("soft OR by CV", "or"), ("learned question by CV", "learned"), ("question prior by CV", "question ")):
            c = [v for k, v in r.items() if k == "mean" or k.startswith(pre)]
            q[name] = min(c, key=lambda v: v[0])[1]
    no = lambda t: family(t) != "legal: Diversity"
    print(f"{len(R)} tasks; mean pool {np.mean([r['mean'] for r in R.values()]):.4f} test bits; largest relative gradient",
          f"{max(v[3] for r in D.values() for v in r.values()):.1e}; differences from the mean pool")
    for k in sorted({k for r in R.values() for k in r} - {"mean"}):
        Q = {t: r for t, r in R.items() if k in r}
        line(k, paired(Q, k, "mean"))
        line("    without Diversity", paired(Q, k, "mean", no))


if __name__ == "__main__":
    main()
