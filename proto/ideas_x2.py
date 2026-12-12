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


def maxsim_d(Q, S, chunk=64, reduce="mean"):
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
