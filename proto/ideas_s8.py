"""Batch 8: analysis items of research/improvements.md that are experiments in the harness
(controls, split-averaged c, quantization, distillation, memory size)."""
import json
import pathlib

import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, fit_score, idea, lr_probs, ref_cands
from ideas_s4 import grid_model, score_model
from ideas_s5 import chosen_model, kernel_readings, plain, prior_of
from ideas_s6 import W, enc_task

HERE = pathlib.Path(__file__).parent


@idea(313)
def random_label_control(t):
    """Control: the stored labels in the readings shuffled (LR keeps the true labels); the
    readings should then add nothing."""
    perm = torch.tensor(np.random.default_rng(13).permutation(len(t.ys)))
    Ysh = t.Ys[perm]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, Ys=Ysh), tag=" shuffled memory labels")


@idea(314)
def random_embedding_control(t):
    """Control: readings on a random 64-dimensional Gaussian projection of the embeddings
    (renormalized): how much of the gain survives without most of the semantics."""
    from ideas import transformed
    g = torch.Generator(device="cpu").manual_seed(21)
    R = torch.randn(t.xs.shape[1], 64, generator=g, dtype=torch.float64, device="cpu").to(torch.get_default_device())
    return transformed(t, lambda x, t: x @ R)


@idea(38)
def split_averaged_c(t):
    """c fixed to the mean of this task's c vectors from the other BGE splits (1-3 of the
    stored c vectors, same encoder only for BGE; MiniLM has one split, so its own BGE splits
    are used); only W and b fitted."""
    enc, task = enc_task(t)
    rows = [r["c"] for r in json.load(open(HERE / "results" / "sslr" / "cvec_bge.json"))
            if r["task"] == task and r["split"] != t.split]
    if not rows:
        return ref_cands(t)
    c = np.mean(rows, 0)
    c = c / c.sum()
    grid = [(C, None, 0.0) for C in sslr.CS_READ_LOW]
    cand = []
    for a in BACKOFF:
        Fs, Fv, Ft = t.F(a)
        m = sslr.fit(t.xs, t.ys, Fs, grid, False, t.K, fixed=list(c))
        vs, ts = sslr.score(m, t.xv, Fv, t.yv, False), sslr.score(m, t.xt, Ft, t.yt, False)
        cand += [(vb, tb, acc, f"C={C_:g} a={a:g} split-mean c") for (C_, _, _), (vb, _), (tb, acc) in zip(grid, vs, ts)]
    return cand


@idea(98)
def distance_quantization(t):
    """Reading distances quantized to 6 bits (64 uniform steps over [0, 2]) before the kernel:
    how much precision the distances need."""
    q = lambda D: torch.round(D / 2 * 63) / 63 * 2
    D3 = (q(dist(t.xs, t.xs)), q(dist(t.xv, t.xs)), q(dist(t.xt, t.xs)))
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, W, a, D3=D3), tag=" 6-bit distances")


@idea(283)
def c_precision(t):
    """The chosen reference model with c quantized to steps of 1/8 (3 fractional bits); W
    and b kept; then b refitted? no: plain rounding, to measure the bits lost."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    _, Fv, Ft = t.F(a)
    with torch.no_grad():
        c = m.c[gi].clone()
        zt = m(t.xt, Ft)[gi] - torch.einsum("nkl,l->nk", Ft, c)
        cq = torch.round(c * 8) / 8
        zt = zt + torch.einsum("nkl,l->nk", Ft, cq)
    tb = float(sslr.bits(zt[None], t.yt, False).mean())
    return [(cand[g][0], tb, float((zt.argmax(1) == t.yt).double().mean()), cand[g][3] + " c in 1/8 steps")]


@idea(140)
def distill_to_lr(t):
    """Distillation: an LR (no readings) trained on the chosen reference model's soft
    predictions for the stored points (readings leave-one-out); C on the fine grid. How much
    of the gain is linearly expressible?"""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    Fs, Fv, Ft = t.F(a)
    with torch.no_grad():
        Ps = torch.softmax(m(t.xs, Fs)[gi], -1)
    out = []
    n = len(t.xs)
    for C in sslr.CS_FINE:
        Wp = torch.zeros(t.xs.shape[1], t.K, requires_grad=True)
        bp = torch.zeros(t.K, requires_grad=True)
        opt = torch.optim.LBFGS([Wp, bp], lr=1.0, max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = -(torch.log_softmax(t.xs @ Wp + bp, 1) * Ps).sum(1).mean() + (Wp ** 2).sum() / (2 * C * n)
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            zv, zt = t.xv @ Wp + bp, t.xt @ Wp + bp
        out.append((float(sslr.bits(zv[None], t.yv, False).mean()), float(sslr.bits(zt[None], t.yt, False).mean()),
                    float((zt.argmax(1) == t.yt).double().mean()), f"distilled LR C={C:g}"))
    return out


@idea(227)
def half_memory(t):
    """Memory size: the readings over a random half of the stored set (LR on all); with 1302's
    quarter memory this traces bits against memory size."""
    keep = torch.zeros(len(t.xs))
    keep[torch.tensor(np.random.default_rng(14).permutation(len(t.xs))[:len(t.xs) // 2])] = 1
    w = lambda D, tau: torch.exp(-D / tau) * keep[None]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a), tag=" half memory")


@idea(2270)
def quarter_memory(t):
    """As 227 with a quarter of the stored set in the memory."""
    keep = torch.zeros(len(t.xs))
    keep[torch.tensor(np.random.default_rng(14).permutation(len(t.xs))[:len(t.xs) // 4])] = 1
    w = lambda D, tau: torch.exp(-D / tau) * keep[None]
    return grid_model(t, plain(t), F=lambda a: kernel_readings(t, w, a), tag=" quarter memory")


@idea(282)
def prequential(t):
    """Prequential coding of the test labels: test examples coded in order with the chosen
    reference model, each coded label then joining the memory (no refit of W, b, c)."""
    cand, where, g = chosen_model(t)
    a, gi, m = where[g]
    xm, Ym = t.xs, t.Ys
    prior = prior_of(t)
    tot, hit = 0.0, 0
    with torch.no_grad():
        for i in range(len(t.xt)):
            x = t.xt[i:i + 1]
            D = dist(x, xm)
            F = torch.stack([torch.log(((torch.exp(-D / tau) @ Ym + a * prior) / (torch.exp(-D / tau).sum(1, keepdim=True) + a)).clamp_min(1e-12))
                             for tau in LADDER], 2)
            z = m(x, F)[gi]
            tot += float(sslr.bits(z[None], t.yt[i:i + 1], False).mean())
            hit += int(z.argmax(1) == t.yt[i])
            xm = torch.cat([xm, x])
            Ym = torch.cat([Ym, torch.nn.functional.one_hot(t.yt[i:i + 1], t.K).double()])
    return [(cand[g][0], tot / len(t.xt), hit / len(t.xt), cand[g][3] + " prequential")]
