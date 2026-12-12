"""Simulations on the development tasks that do not fit the bits-on-test harness:

  215/245  out-of-distribution detection and open-set rejection (held-out classes)
  217      continual learning: add stored examples to memory without refitting
  218      unlearning: remove stored examples from memory, compared with retraining
  238      active learning: random, LR margin and reading-entropy selection

Each uses the reference's validation choice (setting and backoff, from the idea-0 dump of
the same task) fitted alone. One json per task and experiment in results/xp/<id>/.

    python3 xp_sim.py EXP TASK [--device cpu]
"""
import argparse
import json
import pathlib
import re

import numpy as np
import torch

import sslr
from ideas import LADDER, Task, dist

HERE = pathlib.Path(__file__).parent
NL = lambda p: float(-torch.log2(p.clamp_min(1e-12)).mean())


def choice(t):
    """(a, (C, Cc, T)) chosen by the reference on validation, from the idea-0 dump."""
    enc = "minilm" if t.name.startswith("minilm/") else "bge"
    d = np.load(HERE / "results" / "ideas" / "0" / f"{enc}__{t.name.split('/')[-1]}_s0.npz")
    nl = -np.log2(np.clip(d["ref_v"], 1e-12, 1)).mean(1)
    tag = str(d["ref_tag"][int(np.argmin(nl))])
    f = lambda k: float(re.search(rf"{k}=([0-9.e-]+)", tag).group(1))
    return f("a"), (f("C"), f("Cc"), f("T"))


def readings(xq, xs, ys, K, a, loo=False):
    Ys = torch.nn.functional.one_hot(ys, K).double()
    return sslr.readings(xq, xs, Ys, LADDER, a, False, self_loo=loo)


def fit(xs, ys, K, a, setting, memory=None):
    """Joint model on (xs, ys); readings from memory (xm, ym), default the training set."""
    xm, ym = memory if memory is not None else (xs, ys)
    same = memory is None
    Fs = readings(xs, xm, ym, K, a, loo=same)
    return sslr.fit(xs, ys, Fs, [setting], False, K, coef="shared")


@torch.no_grad()
def predict(m, xq, xm, ym, K, a):
    return torch.softmax(m(xq, readings(xq, xm, ym, K, a))[0], -1)


def fit_lr(xs, ys, K, C):
    return sslr.fit(xs, ys, None, [(C, None, 0.0)], False, K)


def auroc(score_in, score_out):
    """P(score_out > score_in): higher score = more out-of-distribution."""
    s = torch.cat([score_in, score_out])
    r = torch.empty_like(s)
    r[s.argsort()] = torch.arange(1, len(s) + 1, dtype=s.dtype)
    n1, n2 = len(score_in), len(score_out)
    return float((r[n1:].sum() - n2 * (n2 + 1) / 2) / (n1 * n2))


def peak_level(xs):
    D = dist(xs, xs)
    D.fill_diagonal_(float("inf"))
    d1 = float(D.min(1).values.median())
    return int(np.argmin(np.abs(np.log(np.asarray(LADDER) / (0.17 * d1)))))


# ---------------------------------------------------------------- 215 / 245

def ood(t, a, setting):
    """Hold out class B (test) and class A (validation calibration) entirely; train on the rest.
    AUROC of OOD scores, and open-set bits with p(none) from a logistic fit on validation."""
    cnt = torch.bincount(t.yt, minlength=t.K)
    if t.K < 4:
        return {"skipped": "K < 4"}
    order = torch.argsort(cnt, descending=True)
    B, A = int(order[1]), int(order[2])          # two well-populated classes, not the largest
    keep = lambda y: (y != A) & (y != B)
    ks, kv = keep(t.ys), keep(t.yv)
    remap = torch.full((t.K,), -1, dtype=torch.long)
    rest = [k for k in range(t.K) if k not in (A, B)]
    remap[rest] = torch.arange(len(rest))
    K2 = len(rest)
    xs, ys = t.xs[ks], remap[t.ys[ks]]
    m = fit(xs, ys, K2, a, setting)
    lr = fit_lr(xs, ys, K2, setting[0])
    j = peak_level(xs)

    def scores(xq):
        P = predict(m, xq, xs, ys, K2, a)
        with torch.no_grad():
            Pl = torch.softmax(lr(xq, None)[0], -1)
        D = dist(xq, xs)
        dens = torch.logsumexp(-D / LADDER[j], 1)
        return {"ref_maxprob": -P.max(1).values, "lr_maxprob": -Pl.max(1).values,
                "density": -dens, "nn_cos": D.min(1).values}, P, Pl
    sin, _, _ = scores(t.xt[keep(t.yt)])
    sout, _, _ = scores(t.xt[t.yt == B])
    res = {"K": t.K, "held_out": [A, B], "n_in": int(keep(t.yt).sum()), "n_out": int((t.yt == B).sum())}
    res["auroc"] = {k: auroc(sin[k], sout[k]) for k in sin}

    # open set (245): p(none) = σ(α s + β) on validation (in-distribution vs class A), then
    # test bits over in-distribution (true class) and class B (target "none")
    vin, Pv, Plv = scores(t.xv[kv])
    vout, _, _ = scores(t.xv[t.yv == A])
    for k in ("density", "lr_maxprob", "ref_maxprob"):
        s = torch.cat([vin[k], vout[k]])
        mu, sd = s.mean(), s.std() + 1e-9
        z = ((s - mu) / sd)[:, None]
        lab = torch.cat([torch.zeros(len(vin[k])), torch.ones(len(vout[k]))])
        w = torch.zeros(2, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(w[0] * z[:, 0] + w[1], lab) + 1e-3 * (w ** 2).sum()
            l.backward()
            return l
        opt.step(cl)
        pn = lambda sc: torch.sigmoid(w[0].detach() * (sc - mu) / sd + w[1].detach())
        xin, yin = t.xt[keep(t.yt)], remap[t.yt[keep(t.yt)]]
        P = predict(m, xin, xs, ys, K2, a) if k != "lr_maxprob" else torch.softmax(lr(xin, None)[0].detach(), -1)
        b_in = -torch.log2((1 - pn(sin[k])) * P.gather(1, yin[:, None])[:, 0]).clamp_max(40)
        b_out = -torch.log2(pn(sout[k]).clamp_min(1e-12))
        res[f"open_bits_{k}"] = float(torch.cat([b_in, b_out]).mean())
    return res


# ---------------------------------------------------------------- 217

def continual(t, a, setting):
    """Fit on half H1 of the stored set; add H2 to memory without refitting; compare with no
    addition and with refitting on H1 ∪ H2."""
    g = torch.Generator().manual_seed(0)
    p = torch.randperm(len(t.ys), generator=g)
    h1, h2 = p[: len(p) // 2], p[len(p) // 2:]
    x1, y1 = t.xs[h1], t.ys[h1]
    m1 = fit(x1, y1, t.K, a, setting)
    b_no = NL(predict(m1, t.xt, x1, y1, t.K, a).gather(1, t.yt[:, None]))
    b_add = NL(predict(m1, t.xt, t.xs, t.ys, t.K, a).gather(1, t.yt[:, None]))
    mall = fit(t.xs, t.ys, t.K, a, setting)
    b_all = NL(predict(mall, t.xt, t.xs, t.ys, t.K, a).gather(1, t.yt[:, None]))
    lr1, lra = fit_lr(x1, y1, t.K, setting[0]), fit_lr(t.xs, t.ys, t.K, setting[0])
    with torch.no_grad():
        l1 = NL(torch.softmax(lr1(t.xt, None)[0], -1).gather(1, t.yt[:, None]))
        la = NL(torch.softmax(lra(t.xt, None)[0], -1).gather(1, t.yt[:, None]))
    return {"half": b_no, "half_plus_memory": b_add, "refit_all": b_all, "lr_half": l1, "lr_all": la,
            "share_of_refit_gain": (b_no - b_add) / (b_no - b_all) if abs(b_no - b_all) > 1e-9 else None}


# ---------------------------------------------------------------- 218

def unlearn(t, a, setting):
    """Forget a random 20 % of the stored set. 'Memory removal' drops it from the readings only;
    'retrain' refits without it. Influence = mean bits on the forget set (higher = less
    remembered) and test bits."""
    g = torch.Generator().manual_seed(1)
    p = torch.randperm(len(t.ys), generator=g)
    nf = len(p) // 5
    fset, kset = p[:nf], p[nf:]
    xf, yf, xk, yk = t.xs[fset], t.ys[fset], t.xs[kset], t.ys[kset]
    m = fit(t.xs, t.ys, t.K, a, setting)
    mr = fit(xk, yk, t.K, a, setting)
    with torch.no_grad():
        full = predict(m, xf, t.xs, t.ys, t.K, a)                  # forget set still in memory
        removed = predict(m, xf, xk, yk, t.K, a)                   # dropped from memory, no refit
        retrained = predict(mr, xf, xk, yk, t.K, a)
    tb = lambda mm, xm, ym: NL(predict(mm, t.xt, xm, ym, t.K, a).gather(1, t.yt[:, None]))
    pt = lambda P: NL(P.gather(1, yf[:, None]))
    return {"forget_bits_in_memory": pt(full), "forget_bits_removed": pt(removed),
            "forget_bits_retrained": pt(retrained),
            "test_bits_full": tb(m, t.xs, t.ys), "test_bits_removed": tb(m, xk, yk),
            "test_bits_retrained": tb(mr, xk, yk)}


# ---------------------------------------------------------------- 238

def active(t, a, setting, budget=None, rounds=5):
    """Start with 2 per class; add the budget in `rounds` equal steps; strategies: random,
    LR margin (smallest top-2 gap), reading entropy at the peak level (most mixed neighbours)."""
    rng = np.random.default_rng(0)
    y = t.ys.cpu().numpy()
    start = np.concatenate([rng.permutation(np.flatnonzero(y == k))[:2] for k in range(t.K)])
    budget = budget or min(len(y) // 3, 20 * t.K)
    step = max(1, (budget - len(start)) // rounds)
    out = {}
    for strat in ("random", "lr_margin", "reading_entropy"):
        lab = list(start)
        for _ in range(rounds):
            pool = np.setdiff1d(np.arange(len(y)), lab)
            xs, ys = t.xs[lab], t.ys[lab]
            if strat == "random":
                pick = rng.permutation(pool)[:step]
            elif strat == "lr_margin":
                lr = fit_lr(xs, ys, t.K, setting[0])
                with torch.no_grad():
                    P = torch.softmax(lr(t.xs[pool], None)[0], -1)
                top = P.topk(2, 1).values
                pick = pool[torch.argsort(top[:, 0] - top[:, 1])[:step].cpu().numpy()]
            else:
                F = readings(t.xs[pool], xs, ys, t.K, a)
                j = peak_level(t.xs)
                H = -(F[:, :, j].exp() * F[:, :, j]).sum(1)
                pick = pool[torch.argsort(H, descending=True)[:step].cpu().numpy()]
            lab += list(pick)
        xs, ys = t.xs[lab], t.ys[lab]
        m = fit(xs, ys, t.K, a, setting)
        out[strat] = NL(predict(m, t.xt, xs, ys, t.K, a).gather(1, t.yt[:, None]))
    out["n_labelled"] = len(lab)
    return out


EXPS = {"215": ood, "217": continual, "218": unlearn, "238": active}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS))
    ap.add_argument("name")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_device(args.device)
    torch.set_default_dtype(torch.float64)
    t = Task(args.name, 0)
    a, setting = choice(t)
    res = EXPS[args.exp](t, a, setting)
    res.update(task=args.name, a=a, setting=setting)
    out = HERE / "results" / "xp" / args.exp
    out.mkdir(parents=True, exist_ok=True)
    enc = "minilm" if args.name.startswith("minilm/") else "bge"
    json.dump(res, open(out / f"{enc}__{args.name.split('/')[-1]}.json", "w"), indent=1)
    print(json.dumps(res)[:400])


if __name__ == "__main__":
    main()
