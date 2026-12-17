"""X ideas on the per-text representations of embed_tokens.py (cache/mteb_tok): 270, 271, 272,
189, 183, 276, 184. Each new similarity is a second reading bank (16 levels on its own relative
ladder, one shared c over all 32 levels) unless said otherwise."""
import pathlib

import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, fit_score, idea, ref_cands
from ideas_x import base_name, bank, rel_ladder, split_index, unit, with_bank

HERE = pathlib.Path(__file__).parent
TOK = HERE / "cache" / "mteb_tok"


def tok_cache(t, key, required=False):
    """The task's cache, or None; a required cache that is not there yet fails the run (the
    queue retries it on its next pass) instead of quietly reporting the reference."""
    p = TOK / key / f"{base_name(t)}.npz"
    if required and not p.exists():
        raise FileNotFoundError(p)
    return np.load(p) if p.exists() else None


def rows3(t, arr):
    return tuple(torch.as_tensor(np.asarray(arr[idx], dtype=np.float64)) for idx in split_index(t))


def maxsim_d(Q, S, chunk=16, reduce="mean"):
    """2 − 2·score; score = mean over query vectors of the max cosine to the stored vectors
    (ColBERT MaxSim, normalized), or the max over both (reduce = "max")."""
    out = torch.empty(len(Q), len(S))
    Sf = S.reshape(-1, S.shape[-1])                                   # (ns·m, d)
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk]                                            # (b, mq, d)
        sim = torch.einsum("bqd,sd->bqs", q, Sf).reshape(len(q), q.shape[1], len(S), S.shape[1])
        best = sim.max(3).values                                      # (b, mq, ns)
        out[i:i + chunk] = best.mean(1) if reduce == "mean" else best.max(1).values
    return (2.0 - 2.0 * out).clamp_min(0.0)


def d3_from(t, Xs, Xv, Xt, f):
    return (f(Xs, Xs), f(Xv, Xs), f(Xt, Xs))


def fallback(t, why):
    return [(v, b, a, tag + f" ({why})") for v, b, a, tag in ref_cands(t)]


@idea(270)
def late_interaction(t):
    """ColBERT-style readings: MaxSim over 32 MiniLM token vectors per text, as a second bank."""
    c = tok_cache(t, "tokens", required=True)
    Xs, Xv, Xt = rows3(t, c["x"])
    D3 = d3_from(t, Xs, Xv, Xt, maxsim_d)
    return with_bank(t, D3, " +maxsim")


@idea(271)
def chunk_max(t):
    """Readings on the best-matching pair of 128-token chunks (MiniLM), as a second bank."""
    c = tok_cache(t, "chunks", required=True)
    Xs, Xv, Xt = rows3(t, c["x"])
    D3 = d3_from(t, Xs, Xv, Xt, lambda a, b: maxsim_d(a, b, reduce="max"))
    return with_bank(t, D3, " +chunk max")


@idea(272)
def augmentation_invariant(t):
    """Readings on the mean of the text's own MiniLM vector and 4 word-dropout copies (LR on
    the task's own embedding); replaces the dense bank."""
    c = tok_cache(t, "augs", required=True)
    from ideas_x import other_encoder
    own = other_encoder(t, "minilm")
    A = rows3(t, c["x"])
    Xs, Xv, Xt = (unit((a.sum(1) + o) / 5.0) for a, o in zip(A, own))
    D3 = (dist(Xs, Xs), dist(Xv, Xs), dist(Xt, Xs))
    cand = []
    for a in BACKOFF:
        cc, _ = fit_score(t, *bank(t, D3, a, LADDER), GRID16, f" a={a:g} aug-mean readings", coef="shared")
        cand += cc
    return cand


@idea(189)
def augmented_memory(t):
    """Two word-dropout copies of every stored example join the stored set (LR and readings);
    a row never reads itself or its own copies (group leave-one-out)."""
    c = tok_cache(t, "augs", required=True)
    enc_own = t.name.startswith("minilm/")
    A = rows3(t, c["x"])[0][:, :2]                                   # (n, 2, 384) MiniLM copies
    if not enc_own:
        return fallback(t, "copies are MiniLM vectors: MiniLM tasks only")
    n = len(t.ys)
    xs = torch.cat([t.xs, A[:, 0], A[:, 1]])
    ys = torch.cat([t.ys, t.ys, t.ys])
    grp = torch.cat([torch.arange(n)] * 3)
    Ys = torch.nn.functional.one_hot(ys, t.K).double()
    same = grp[:, None] == grp[None, :]
    prior = (Ys.sum(0) + 0.5) / (len(Ys) + 0.5 * t.K)

    def R(xq, mask, a):
        D = dist(xq, xs)
        out = []
        for tau in LADDER:
            w = torch.exp(-D / tau)
            if mask is not None:
                w = w.masked_fill(mask, 0.0)
            out.append(torch.log(((w @ Ys + a * prior) / (w.sum(1, keepdim=True) + a)).clamp_min(1e-12)))
        return torch.stack(out, 2)
    xs0, ys0, Ys0 = t.xs, t.ys, t.Ys
    cand = []
    try:
        for a in BACKOFF:
            Fs, Fv, Ft = R(xs, same, a), R(t.xv, None, a), R(t.xt, None, a)
            t.xs, t.ys, t.Ys = xs, ys, Ys
            cc, _ = fit_score(t, Fs, Fv, Ft, GRID16, f" a={a:g} +2 aug copies", coef="shared")
            cand += cc
            t.xs, t.ys, t.Ys = xs0, ys0, Ys0
    finally:
        t.xs, t.ys, t.Ys = xs0, ys0, Ys0
    return cand


@idea(183)
def diff_span(t):
    """Second bank on MiniLM vectors of each text's words that its nearest other text lacks."""
    c = tok_cache(t, "diff", required=True)
    Xs, Xv, Xt = rows3(t, c["x"])
    return with_bank(t, (dist(Xs, Xs), dist(Xv, Xs), dist(Xt, Xs)), " +diff span")


@idea(276)
def splade_bank(t):
    """Second bank on SPLADE sparse term-weight cosine (top 256 terms per text)."""
    c = tok_cache(t, "splade", required=True)
    import scipy.sparse as sp
    idx, val = c["idx"], c["val"].astype(np.float64)
    n = len(idx)
    M = sp.csr_matrix((val.ravel(), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, 30522))
    M = sp.diags(1.0 / np.sqrt(M.multiply(M).sum(1).A.ravel().clip(1e-12))) @ M
    Ms, Mv, Mt = (M[i] for i in split_index(t))
    f = lambda A: (2.0 - 2.0 * torch.as_tensor((A @ Ms.T).toarray())).clamp_min(0.0)
    return with_bank(t, (f(Ms), f(Mv), f(Mt)), " +splade")


@idea(184)
def nli_features(t):
    """ContractNLI: NLI cross-encoder logits of (clause, task description as hypothesis),
    standardized and scaled by s ∈ {0.3, 1}, appended to the LR features; other tasks keep
    the reference."""
    c = tok_cache(t, "nli")
    if c is None:
        return fallback(t, "not ContractNLI")
    Ns, Nv, Nt = rows3(t, c["x"])
    mu, sd = Ns.mean(0), Ns.std(0) + 1e-9
    xs, xv, xt = t.xs, t.xv, t.xt
    F = {a: t.F(a) for a in BACKOFF}
    cand = []
    try:
        for s in (0.3, 1.0):
            t.xs, t.xv, t.xt = (torch.cat([x, s * (N - mu) / sd], 1) for x, N in ((xs, Ns), (xv, Nv), (xt, Nt)))
            for a in BACKOFF:
                cc, _ = fit_score(t, *F[a], GRID16, f" a={a:g} +nli×{s:g}", coef="shared")
                cand += cc
    finally:
        t.xs, t.xv, t.xt = xs, xv, xt
    return cand


@idea(202)
def more_training_rows(t):
    """MiniLM tasks: up to 6000 more labelled rows (beyond the 2000-row sample) join the
    stored set, for LR and readings; validation and test unchanged."""
    p = HERE / "cache" / "mteb_extra" / "minilm" / f"{base_name(t)}.npz"
    if not t.name.startswith("minilm/") or not p.exists():
        return fallback(t, "MiniLM tasks with extra rows only")
    d = np.load(p)
    if len(d["y"]) == 0:
        return fallback(t, "no extra rows")
    from ideas_x import split_index
    split_index(t)
    seen = list(split_index.seen)                       # cached label index → t's class index
    m = {s: k for k, s in enumerate(seen)}
    keep = np.array([y in m for y in d["y"]])
    xe = torch.as_tensor(d["x"][keep], dtype=torch.float64)
    ye = torch.as_tensor([m[y] for y in d["y"][keep]], dtype=torch.long)
    t.xs, t.ys = torch.cat([t.xs, xe]), torch.cat([t.ys, ye])
    t.Ys = torch.nn.functional.one_hot(t.ys, t.K).double()
    t._F = {}
    from ideas import reference
    return [(v, b, a, tag + f" +{len(ye)} rows") for v, b, a, tag in reference(t)[0]]


def rule_hits(t):
    """(stored, validation, test) binary hit matrices of the LLM rules, and the rules."""
    import json
    import re
    p = HERE / "cache" / "llm_rules" / f"{base_name(t)}.json"
    if not p.exists():
        raise FileNotFoundError(p)
    rules = json.load(open(p))
    if not rules:
        return None, rules
    from ideas_x import texts
    pats = [re.compile(r["pattern"], re.I) for r in rules]
    return tuple(torch.tensor([[1.0 if q.search(s) else 0.0 for q in pats] for s in T]) for T in texts(t)), rules


@idea(190)
def llm_rule_features(t):
    """LLM-proposed regex rules (from stored examples only) as binary LR features, scaled by
    s ∈ {0.1, 0.3}; validation decides with the grid (the untrusted-proposer rule: a rule
    only matters if it saves validation bits)."""
    H, rules = rule_hits(t)
    if H is None:
        return fallback(t, "no rules")
    xs, xv, xt = t.xs, t.xv, t.xt
    F = {a: t.F(a) for a in BACKOFF}
    cand = []
    try:
        for s in (0.1, 0.3):
            t.xs, t.xv, t.xt = (torch.cat([x, s * h], 1) for x, h in zip((xs, xv, xt), H))
            for a in BACKOFF:
                cc, _ = fit_score(t, *F[a], GRID16, f" a={a:g} +{len(rules)} rules×{s:g}", coef="shared")
                cand += cc
    finally:
        t.xs, t.xv, t.xt = xs, xv, xt
    return cand


@idea(191)
def llm_rule_table(t):
    """Rules as precedent tables: for each rule, the class distribution of the stored rows it
    fires on (pseudo-count 2 of the prior; leave-one-out for stored rows); a query's reading
    is the mean log distribution over its firing rules (the prior if none fire), added as
    one more level of the shared c."""
    H, rules = rule_hits(t)
    if H is None:
        return fallback(t, "no rules")
    Hs = H[0]
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    cnt = Hs.T @ t.Ys                                                  # (R, K)

    def table(h, own=None):
        c = cnt[None] - (h[:, :, None] * own[:, None, :] if own is not None else 0)   # (n, R, K)
        p = (c + 2 * prior) / (c.sum(2, keepdim=True) + 2)
        lp = torch.log(p)
        nf = h.sum(1, keepdim=True)
        r = (h[:, :, None] * lp).sum(1) / nf.clamp_min(1)
        return torch.where(nf > 0, r, torch.log(prior)[None].expand_as(r))[:, :, None]
    cols = (table(Hs, t.Ys), table(H[1]), table(H[2]))

    def Fx(a):
        return tuple(torch.cat([X, c], 2) for X, c in zip(t.F(a), cols))
    from ideas import with_penalty
    return with_penalty(t, sslr.SSLR.level_penalty, f" +{len(rules)}-rule table", F=Fx)
