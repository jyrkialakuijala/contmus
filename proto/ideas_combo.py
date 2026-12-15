"""Combinations of the single-idea winners (research/idea_notes.md), added one at a time so each
step's contribution can be read off against the previous one:

  500  269 (BGE + MiniLM: LR on both embeddings, two dense banks) + 95 (character 3–5-gram bank)
  501  500 + 270 (ColBERT-style MaxSim bank over 32 MiniLM token vectors)
  502  501 + 234 (label spreading over stored + validation + test as one more column)

All banks share one c under the reference level penalty; the grid, backoffs and validation
choice are the reference's. Not yet combined: the selection winners (141, 142, 61) and the
refit / validation-in-memory steps (132, 133).
"""
import numpy as np
import torch

import sslr
from ideas import BACKOFF, LADDER, dist, idea, with_penalty
from ideas_s4 import label_propagation, peak_index
from ideas_x import bank, other_encoder, sparse_d3, tfidf, unit
from ideas_x2 import d3_from, maxsim_d, rows3, tok_cache


def char_d3(t):
    return sparse_d3(*tfidf(t, analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200_000))


def maxsim_d3(t):
    c = tok_cache(t, "tokens", required=True)
    return d3_from(t, *rows3(t, c["x"]), maxsim_d)


def label_prop_cols(t):
    """234's column: label spreading on the task's own encoder, out-of-fold (5 folds) for the
    stored points; returns col(a) -> (s, v, t) log-probability columns backed off to π."""
    xa = torch.cat([t.xs, t.xv, t.xt])
    ns, nv = len(t.xs), len(t.xv)
    tau = LADDER[peak_index(t)]
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    Y0 = torch.zeros(len(xa), t.K)
    Y0[:ns] = t.Ys
    full = label_propagation(t, xa, Y0, tau)
    oof = torch.zeros(ns, t.K)
    idx = np.random.default_rng(5).permutation(ns)
    for f in range(5):
        held = torch.tensor(np.sort(idx[f::5]))
        Yf = Y0.clone()
        Yf[held] = 0
        oof[held] = label_propagation(t, xa, Yf, tau)[held]

    def one(P, a):
        P = P.clamp_min(0)
        return torch.log(((P + a * prior) / (P.sum(1, keepdim=True) + a)).clamp_min(1e-12))[:, :, None]

    return lambda a: (one(oof, a), one(full[ns:ns + nv], a), one(full[ns + nv:], a))


def combined(t, extra, tag):
    """269's two-encoder model with the extra banks (distance triples, relative ladder each)
    and extra columns (functions a -> (s, v, t)) appended; one shared c over all."""
    mine = "minilm" if t.name.startswith("minilm/") else ""
    other = "" if mine else "minilm"
    os_, ov, ot = (unit(x) for x in other_encoder(t, other))
    D_other = (dist(os_, os_), dist(ov, os_), dist(ot, os_))
    banks = [d for d in extra if isinstance(d, tuple)]
    cols = [c for c in extra if callable(c)]
    own = {a: t.F(a) for a in BACKOFF}               # dense readings on the task's own encoder
    xs, xv, xt = t.xs, t.xv, t.xt
    t.xs, t.xv, t.xt = (torch.cat([p, q], 1) / np.sqrt(2) for p, q in ((xs, os_), (xv, ov), (xt, ot)))

    def F(a):
        parts = [own[a], bank(t, D_other, a, LADDER)] + [bank(t, D, a) for D in banks] + [c(a) for c in cols]
        return tuple(torch.cat([p[i] for p in parts], 2) for i in range(3))
    try:
        return with_penalty(t, sslr.SSLR.level_penalty, tag, F=F)
    finally:
        t.xs, t.xv, t.xt = xs, xv, xt


@idea(500)
def combo_char(t):
    """269 + 95: two encoders (concatenated LR, two dense banks) + character n-gram bank."""
    return combined(t, [char_d3(t)], " 269+95")


@idea(501)
def combo_char_maxsim(t):
    """500 + 270: + MaxSim bank over MiniLM token vectors."""
    return combined(t, [char_d3(t), maxsim_d3(t)], " 269+95+270")


@idea(502)
def combo_all_banks(t):
    """501 + 234: + label spreading column (own encoder, transductive)."""
    return combined(t, [char_d3(t), maxsim_d3(t), label_prop_cols(t)], " 269+95+270+234")
