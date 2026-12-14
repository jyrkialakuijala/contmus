"""Multilingual ideas 405–418 (research/improvements.md §21) on the caches of prep_multiling.py.
Run with ENCS=ml_bgem3 (or another ml_* key); the in-language reference and LR are 2610 / 2611
on the same key.

Parallel tasks (MLMassiveIntent_*, MLMassiveScenario_*, MLSIB200_*) share rows across the 8
languages: row i is the same sentence everywhere, and every language gets the same stored /
validation / test division (sslr.splits depends only on the row count), so a test sentence's
translations are never in any memory. In the stored set's own (leave-one-out) readings, the
row's translations are masked as well as the row itself: at test time no translation of the
query is stored, so the training readings must not see one either."""
import json
import pathlib

import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, fit_score, idea, reference, with_penalty, Task
from ideas_x import base_name, bank, other_encoder, rel_ladder, split_index, texts, unit, with_bank
from ideas_x2 import maxsim_d, rows3, tok_cache

ROOT = pathlib.Path(__file__).parent
LANGS = ["en", "de", "fi", "zh", "ja", "sw", "ar", "ru"]


def key_of(t):
    return t.name.split("/")[0] if "/" in t.name else ""


def parallel_siblings(t):
    """(own language, {lang: task name}) for a parallel task, else (lang, None)."""
    meta = json.load(open(ROOT / "cache" / "mteb_texts" / f"{base_name(t)}.json"))
    if not meta.get("parallel"):
        return meta.get("lang"), None
    stem = base_name(t).rsplit("_", 1)[0]
    return meta["lang"], {l: f"{key_of(t)}/{stem}_{l}" for l in LANGS}


def rows_of(name, idx_kind, t):
    """A sibling's embedding rows for this task's stored / validation / test indices."""
    d = np.load(ROOT / "cache" / "mteb" / f"{name}.npz")
    pool = np.concatenate([d["xtr"], d["xte"]])
    return torch.as_tensor(pool[split_index(t)[idx_kind]], dtype=torch.float64)


def readings_mem(Dq, Ym, taus, a, prior, colw=None, mask=None):
    """Readings over an arbitrary memory: Dq (nq, nm), memory labels Ym (nm, K), the backoff
    prior of the task's own stored set, optional column weights and a (nq, nm) mask of
    excluded pairs."""
    out = []
    for tau in taus:
        w = torch.exp(-Dq / tau)
        if colw is not None:
            w = w * colw[None]
        if mask is not None:
            w = w.masked_fill(mask, 0.0)
        p = (w @ Ym + a * prior) / (w.sum(1, keepdim=True) + a)
        out.append(torch.log(p.clamp_min(1e-12)))
    return torch.stack(out, 2)


def memory(t, sib, langs, centre=False):
    """Stored rows of the given languages (blocks of ns rows each) and the queries' own rows,
    optionally centred per language (each language's stored mean removed, rows renormalized)."""
    own = [t.xs, t.xv, t.xt]
    blocks = [rows_of(sib[l], 0, t) for l in langs]
    if centre:
        mus = [b.mean(0) for b in blocks]
        blocks = [unit(b - mu) for b, mu in zip(blocks, mus)]
        mu_own = t.xs.mean(0)
        own = [unit(x - mu_own) for x in own]
    return torch.cat(blocks), own


def pooled_F(t, sib, langs, a, colw=None, centre=False):
    """(Fs, Fv, Ft) over the memory of the given languages, translations masked for Fs."""
    M, (qs, qv, qt) = memory(t, sib, langs, centre)
    ns, nl = len(t.xs), len(langs)
    Ym = t.Ys.repeat(nl, 1)
    prior = (t.Ys.sum(0) + 0.5) / (ns + 0.5 * t.K)
    mask = torch.eye(ns, dtype=torch.bool).repeat(1, nl)
    return (readings_mem(dist(qs, M), Ym, LADDER, a, prior, colw, mask),
            readings_mem(dist(qv, M), Ym, LADDER, a, prior, colw),
            readings_mem(dist(qt, M), Ym, LADDER, a, prior, colw))


def grid_over(t, Ffun, tag):
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *Ffun(a), GRID16, f" a={a:g}" + tag, coef="shared")
        cand += c
    return cand


def not_parallel(t, why="not parallel"):
    return [(v, b, acc, tag + f" ({why}: reference)") for v, b, acc, tag in reference(t)[0]]


@idea(405)
def pooled_memory(t):
    """Readings over the stored sets of all 8 languages (own language included)."""
    lang, sib = parallel_siblings(t)
    if sib is None:
        return not_parallel(t)
    return grid_over(t, lambda a: pooled_F(t, sib, LANGS, a), " pooled 8 languages")


@idea(4080)
def pooled_centred(t):
    """405 with each language's stored mean removed before reading (408)."""
    lang, sib = parallel_siblings(t)
    if sib is None:
        return not_parallel(t)
    return grid_over(t, lambda a: pooled_F(t, sib, LANGS, a, centre=True), " pooled, centred")


@idea(406)
def two_banks(t):
    """Own-language bank (the reference readings) + other-language bank, shared c over 32."""
    lang, sib = parallel_siblings(t)
    if sib is None:
        return not_parallel(t)
    others = [l for l in LANGS if l != lang]

    def F(a):
        return tuple(torch.cat([X, B], 2) for X, B in zip(t.F(a), pooled_F(t, sib, others, a)))
    return with_penalty(t, sslr.SSLR.level_penalty, " own + other-language banks", F=F)


@idea(417)
def language_gate(t):
    """Pooled memory with other-language kernel weights × e^−γ, γ ∈ {0, 0.5, 2, ∞} by validation."""
    lang, sib = parallel_siblings(t)
    if sib is None:
        return not_parallel(t)
    order = [lang] + [l for l in LANGS if l != lang]
    ns = len(t.xs)
    cand = [(v, b, acc, tag + " γ=∞") for v, b, acc, tag in reference(t)[0]]
    for g in (0.0, 0.5, 2.0):
        colw = torch.cat([torch.ones(ns), torch.full((ns * 7,), float(np.exp(-g)))])
        cand += grid_over(t, lambda a: pooled_F(t, sib, order, a, colw=colw), f" γ={g:g}")
    return cand


def zero_shot_task(t, centre=False):
    """Stored and validation sets from the English sibling, test set from this language."""
    lang, sib = parallel_siblings(t)
    te = Task(sib["en"], t.split)
    xt = t.xt
    if centre:
        mu_en, mu_l = te.xs.mean(0), t.xs.mean(0)          # t.xs: unlabelled in-language text
        te.xs, te.xv = unit(te.xs - mu_en), unit(te.xv - mu_en)
        xt = unit(t.xt - mu_l)
    te.xt, te.yt = xt, t.yt
    te._F = {}
    return te


@idea(4070)
def zero_shot_reference(t):
    """407: English memory and LR, queries in this language (parallel tasks, not English)."""
    lang, sib = parallel_siblings(t)
    if sib is None or lang == "en":
        return not_parallel(t, "English or not parallel")
    return reference(zero_shot_task(t))[0]


@idea(4071)
def zero_shot_lr(t):
    lang, sib = parallel_siblings(t)
    if sib is None or lang == "en":
        return not_parallel(t, "English or not parallel")
    te = zero_shot_task(t)
    m = sslr.fit(te.xs, te.ys, None, [(C, None, 0.0) for C in sslr.CS_FINE], False, te.K)
    vs, ts = sslr.score(m, te.xv, None, te.yv, False), sslr.score(m, te.xt, None, te.yt, False)
    return [(vb, tb, acc, f"LR C={C:g} zero-shot") for C, (vb, _), (tb, acc) in zip(sslr.CS_FINE, vs, ts)]


@idea(4072)
def zero_shot_centred(t):
    """407 + 408: zero-shot with per-language mean removal (memory, LR and queries)."""
    lang, sib = parallel_siblings(t)
    if sib is None or lang == "en":
        return not_parallel(t, "English or not parallel")
    return [(v, b, acc, tag + " centred") for v, b, acc, tag in reference(zero_shot_task(t, True))[0]]


@idea(409)
def m3_sparse_bank(t):
    """Second bank on BGE-M3 lexical weights (cosine of the sparse vectors)."""
    import scipy.sparse as sp
    c = tok_cache(t, "ml_bgem3_sparse", required=True)
    idx, val = c["idx"].astype(np.int64), c["val"].astype(np.float64)
    n = len(idx)
    M = sp.csr_matrix((val.ravel(), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, 250_002))
    M = sp.diags(1.0 / np.sqrt(M.multiply(M).sum(1).A.ravel().clip(1e-12))) @ M
    Ms, Mv, Mt = (M[i] for i in split_index(t))
    f = lambda A: (2.0 - 2.0 * torch.as_tensor((A @ Ms.T).toarray())).clamp_min(0.0)
    return with_bank(t, (f(Ms), f(Mv), f(Mt)), " +m3 sparse")


@idea(410)
def m3_colbert_bank(t):
    """Second bank on BGE-M3 ColBERT MaxSim (32 vectors per text)."""
    c = tok_cache(t, "ml_bgem3_colbert", required=True)
    Xs, Xv, Xt = rows3(t, c["x"])
    D3 = (maxsim_d(Xs, Xs), maxsim_d(Xv, Xs), maxsim_d(Xt, Xs))
    return with_bank(t, D3, " +m3 colbert")


@idea(418)
def second_multilingual_bank(t):
    """93 in the multilingual setting: a second bank from another multilingual encoder
    (mE5-large for BGE-M3 tasks, BGE-M3 for the others)."""
    enc = "ml_me5l" if key_of(t) == "ml_bgem3" else "ml_bgem3"
    rs, rv, rt = other_encoder(t, enc)
    D3 = (dist(rs, rs), dist(rv, rs), dist(rt, rs))
    return with_bank(t, D3, f" +{enc} bank", taus=rel_ladder(D3[0]))


@idea(419)
def translated_bank(t):
    """413 as a second bank: readings on the LLM-translated English text (English BGE, ml_trans)
    next to the BGE-M3 readings, as 418 did with mE5. Tasks without a translation (all but
    MASSIVE intent and SIB200 in de, fi, zh, sw) return the reference unchanged."""
    if not (ROOT / "cache" / "mteb" / "ml_trans" / f"{base_name(t)}.npz").exists():
        from ideas import ref_cands
        return [(v, b, a, tag + " (no translation: reference)") for v, b, a, tag in ref_cands(t)]
    rs, rv, rt = other_encoder(t, "ml_trans")
    D3 = (dist(rs, rs), dist(rv, rs), dist(rt, rs))
    return with_bank(t, D3, " +ml_trans bank", taus=rel_ladder(D3[0]))
