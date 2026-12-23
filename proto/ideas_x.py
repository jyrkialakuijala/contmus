"""Ideas that need more than the cached embeddings: the texts (cache/mteb_texts), other
encoders, or new reading banks from non-dense similarities.

Everything is aligned with sslr.splits through split_index(), which repeats its index
arithmetic on the pooled (train ++ test) rows."""
import json
import pathlib

import numpy as np
import torch

import sslr
from ideas import (BACKOFF, GRID16, LADDER, dist, fit_score, fit_score_x, idea, knn_dist,
                   readings_d, with_penalty)

ROOT = pathlib.Path(__file__).parent
TEXTS = ROOT / "cache" / "mteb_texts"
XCACHE = ROOT / "cache" / "mteb_x"


def base_name(t):
    """Task name without the encoder prefix (minilm/…)."""
    return t.name.split("/")[-1]


def split_index(t):
    """Row indices (into train ++ test of the npz) of the stored, validation and test sets."""
    d = np.load(ROOT / "cache" / "mteb" / f"{t.name}.npz")
    ytr, yte = d["ytr"], d["yte"]
    ntr = len(ytr)
    rows_tr, rows_te = np.arange(ntr), ntr + np.arange(len(yte))
    if t.split:
        y = np.concatenate([ytr, yte]); rows = np.concatenate([rows_tr, rows_te])
        q = np.random.default_rng(90_000 + t.split).permutation(len(y))
        rows_tr, rows_te = rows[q[:ntr]], rows[q[ntr:]]
        ytr, yte = y[q[:ntr]], y[q[ntr:]]
    perm = np.random.default_rng(31_000 + t.split).permutation(len(ytr))
    nv = len(perm) // 4
    iv, it = perm[:nv], perm[nv:]
    seen = np.unique(ytr[it])
    kv, kt = np.isin(ytr[iv], seen), np.isin(yte, seen)
    split_index.seen = seen
    return rows_tr[it], rows_tr[iv][kv], rows_te[kt]


def texts(t):
    """(stored, validation, test) texts, aligned with t.xs, t.xv, t.xt."""
    d = json.load(open(TEXTS / f"{base_name(t)}.json"))
    pool = d["tr"] + d["te"]
    return tuple([pool[i] for i in idx] for idx in split_index(t))


def label_names(t):
    """Names of the task's classes (in t's class order), from label_text where MTEB has it."""
    d = json.load(open(TEXTS / f"{base_name(t)}.json"))
    lt = json.load(open(TEXTS / "_label_text.json")).get(base_name(t), {})
    split_index(t)
    return [lt.get(str(d["label_names"][s]), str(d["label_names"][s])) for s in split_index.seen]


def aligned(t, pool):
    """Any per-row array over train ++ test, cut into (stored, validation, test) tensors."""
    return tuple(torch.as_tensor(pool[idx]).to(torch.get_default_dtype()) for idx in split_index(t))


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def other_encoder(t, enc):
    """Embeddings of the same rows from another cached encoder ('' = BGE base, 'minilm', …)."""
    p = ROOT / "cache" / "mteb" / (f"{enc}/" if enc else "") / f"{base_name(t)}.npz"
    d = np.load(p)
    return aligned(t, np.concatenate([d["xtr"], d["xte"]]))


def rel_ladder(D):
    """16 half-octave levels centred on 0.17 × the median leave-one-out 1-NN distance of D."""
    D = D.clone()
    D.fill_diagonal_(float("inf"))
    d1 = float(D.min(1).values.median().clamp_min(1e-4))
    return 0.17 * d1 * 2.0 ** ((np.arange(16) - 8) / 2.0)


def bank(t, D3, a, taus=None):
    """Readings of the labels of the stored set from given distance matrices (s×s, v×s, t×s)."""
    taus = rel_ladder(D3[0]) if taus is None else taus
    return (readings_d(D3[0], t.Ys, taus, a, loo=True), readings_d(D3[1], t.Ys, taus, a),
            readings_d(D3[2], t.Ys, taus, a))


def with_bank(t, D3, tag, taus=None):
    """The reference with a second reading bank (16 more levels, shared c over all 32)."""
    def F(a):
        return tuple(torch.cat([X, B], 2) for X, B in zip(t.F(a), bank(t, D3, a, taus)))
    return with_penalty(t, sslr.SSLR.level_penalty, tag, F=F)


def bank_only(t, D3, tag, taus=None):
    """LR + readings from the given distances only (the bank replaces the dense readings)."""
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *bank(t, D3, a, taus), GRID16, f" a={a:g}" + tag, coef="shared")
        cand += c
    return cand


def cos_d(A, B):
    return (2.0 - 2.0 * (A @ B.T)).clamp_min(0.0)


def sparse_d3(Ms, Mv, Mt):
    """2 − 2cos for L2-normalized sparse rows (scipy), as dense torch tensors."""
    f = lambda A, B: torch.as_tensor((A @ B.T).toarray())
    return tuple(cos_d_from_sim(f(M, Ms)) for M in (Ms, Mv, Mt))


def cos_d_from_sim(S):
    return (2.0 - 2.0 * S.to(torch.get_default_dtype())).clamp_min(0.0)


def tfidf(t, **kw):
    """TF-IDF fitted on the stored texts only, rows L2-normalized."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    ts, tv, tt = texts(t)
    v = TfidfVectorizer(sublinear_tf=True, **kw).fit(ts)
    return v.transform(ts), v.transform(tv), v.transform(tt)


def dense_d3(t):
    return dist(t.xs, t.xs), dist(t.xv, t.xs), dist(t.xt, t.xs)


# ---------------------------------------------------------------- lexical banks

@idea(94)
def lexical_bank(t):
    """A second bank of readings on TF-IDF cosine (word 1–2-grams, sublinear tf, fitted on
    the stored texts), on its own relative ladder, next to the 16 dense levels."""
    return with_bank(t, sparse_d3(*tfidf(t, ngram_range=(1, 2), min_df=1)), " +tfidf")


@idea(95)
def char_bank(t):
    """A second bank on character 3–5-gram TF-IDF cosine (within word boundaries)."""
    return with_bank(t, sparse_d3(*tfidf(t, analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                         max_features=200_000)), " +char")


@idea(99)
def mixed_kernel(t):
    """Product kernel: exp(−d_dense/τ) · exp(−d_lex/τ') = one bank on d_dense + r·d_lex,
    r = ratio of the median 1-NN distances, replacing the dense bank."""
    Dd, Dl = dense_d3(t), sparse_d3(*tfidf(t, ngram_range=(1, 2)))
    r = rel_ladder(Dd[0])[8] / rel_ladder(Dl[0])[8]
    D3 = tuple(a + r * b for a, b in zip(Dd, Dl))
    return bank_only(t, D3, " dense×tfidf", taus=np.asarray(LADDER) * 2.0)


@idea(198)
def entity_bank(t):
    """A second bank on entity overlap: Jaccard distance between sets of capitalized
    phrases, numbers, dates and money amounts (regex), as 2·(1 − J)."""
    import re
    pat = re.compile(r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)|(?:\$?\d[\d,.]*%?)|"
                     r"(?:January|February|March|April|May|June|July|August|September|October|"
                     r"November|December)")
    sets = [[set(m.group(0).lower() for m in pat.finditer(x)) for x in T] for T in texts(t)]
    vocab = {w: i for i, w in enumerate(sorted(set().union(*sets[0])))}
    import scipy.sparse as sp

    def mat(S):
        r, c = [], []
        for i, s in enumerate(S):
            for w in s:
                if w in vocab:
                    r.append(i); c.append(vocab[w])
        return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(S), max(len(vocab), 1)))
    Ms, Mv, Mt = (mat(S) for S in sets)
    ns = np.asarray(Ms.sum(1)).ravel()

    def jd(M):
        inter = torch.as_tensor((M @ Ms.T).toarray())
        nq = torch.as_tensor(np.asarray(M.sum(1)).ravel())[:, None]
        union = (nq + torch.as_tensor(ns)[None] - inter).clamp_min(1.0)
        return (2.0 * (1.0 - inter / union)).to(torch.get_default_dtype())
    return with_bank(t, (jd(Ms), jd(Mv), jd(Mt)), " +entities")


# ---------------------------------------------------------------- encoders

@idea(269)
def encoder_ensemble(t):
    """BGE and MiniLM together: LR on both embeddings concatenated, and two reading banks
    (16 levels each) with one shared c."""
    mine = "minilm" if t.name.startswith("minilm/") else ""
    other = "" if mine else "minilm"
    os_, ov, ot = (unit(x) for x in other_encoder(t, other))
    D3 = (dist(os_, os_), dist(ov, os_), dist(ot, os_))
    own = {a: t.F(a) for a in BACKOFF}              # dense readings from the task's own encoder
    xs, xv, xt = t.xs, t.xv, t.xt
    t.xs, t.xv, t.xt = (torch.cat([p, q], 1) / np.sqrt(2) for p, q in ((xs, os_), (xv, ov), (xt, ot)))
    try:
        F = lambda a: tuple(torch.cat([X, B], 2) for X, B in zip(own[a], bank(t, D3, a, LADDER)))
        return with_penalty(t, sslr.SSLR.level_penalty, f" +{other or 'bge'} bank, concat LR", F=F)
    finally:
        t.xs, t.xv, t.xt = xs, xv, xt


# ---------------------------------------------------------------- label names

def label_embeddings(t):
    """Label names embedded with the task's own encoder (MiniLM or BGE base)."""
    from sentence_transformers import SentenceTransformer
    names = label_names(t)
    model = ("sentence-transformers/all-MiniLM-L6-v2" if t.name.startswith("minilm/")
             else "BAAI/bge-base-en-v1.5")
    # ideas.main() sets global default device/dtype (often cuda/float64); temporarily
    # switch to cpu/float32 so SentenceTransformer does not dispatch CUDA kernels on CPU.
    prev_dev, prev_dt = torch.get_default_device(), torch.get_default_dtype()
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float32)
    try:
        m = SentenceTransformer(model, device="cpu")
        e = m.encode([str(n).replace("_", " ") for n in names], normalize_embeddings=True)
    finally:
        torch.set_default_device(prev_dev)
        torch.set_default_dtype(prev_dt)
    return torch.as_tensor(e, dtype=prev_dt, device=prev_dev), names


def informative_names(names):
    """Label names that are words, not 0/1/yes/no codes."""
    trivial = {"0", "1", "2", "3", "4", "yes", "no", "true", "false", "positive", "negative"}
    return sum(str(n).strip().lower() not in trivial for n in names) >= max(2, len(names) // 2)


@idea(241)
def label_name_prior(t):
    """Prior from the label names: log softmax over classes of cos(x, name_k)/0.05 as an
    extra reading column (one more level), where the names are informative words."""
    E, names = label_embeddings(t)
    if not informative_names(names) or len(names) != t.K:
        from ideas import ref_cands
        return [(v, b, a, tag + " (names uninformative)") for v, b, a, tag in ref_cands(t)]
    z = lambda x: torch.log_softmax((x @ E.T) / 0.05, 1)[:, :, None]

    def F(a):
        return tuple(torch.cat([X, z(x)], 2) for X, x in zip(t.F(a), (t.xs, t.xv, t.xt)))
    return with_penalty(t, sslr.SSLR.level_penalty, " +name prior", F=F)


@idea(242)
def label_bank(t, fallback=None):
    """Label names as stored examples: each name joins the stored set with its class, at
    weight w ∈ {1, 5} (a pseudo-count), in every level's kernel sum."""
    E, names = label_embeddings(t)
    if not informative_names(names) or len(names) != t.K:
        if fallback is None:
            from ideas import ref_cands
            base = ref_cands(t)
        else:
            base = fallback(t)
        return [(v, b, a, tag + " (names uninformative)") for v, b, a, tag in base]
    prior = (t.Ys.sum(0) + 0.5) / (len(t.Ys) + 0.5 * t.K)
    cand = []
    for wgt in (1.0, 5.0):
        def R(xq, a, loo):
            out = []
            pr = sslr.loo_prior(t.Ys) if loo else prior
            for tau in LADDER:
                w = torch.exp(-dist(xq, t.xs) / tau)
                if loo:
                    w.fill_diagonal_(0.0)
                wl = wgt * torch.exp(-dist(xq, E) / tau)           # (n, K): one name per class
                p = (w @ t.Ys + wl + a * pr) / (w.sum(1, keepdim=True) + wl.sum(1, keepdim=True) + a)
                out.append(torch.log(p.clamp_min(1e-12)))
            return torch.stack(out, 2)
        for a in BACKOFF:
            F3 = (R(t.xs, a, True), R(t.xv, a, False), R(t.xt, a, False))
            c, _ = fit_score(t, *F3, GRID16, f" a={a:g} names w={wgt:g}", coef="shared")
            cand += c
    return cand


# ---------------------------------------------------------------- other encoders

@idea(2610)
def reference_any_encoder(t):
    """The reference on any cached encoder (<enc>/<task>), for 261/262/17/277/192/199/194/274;
    also stores the chosen c and the median 1-NN distance."""
    from ideas import CACHE, reference
    cand, where = reference(t)
    g = int(np.argmin([c[0] for c in cand]))
    a, gi, m = where[g]
    CACHE["c"] = m.c.detach()[gi]
    D = dist(t.xs, t.xs)
    D.fill_diagonal_(float("inf"))
    CACHE["d1"] = D.min(1).values.median()
    return cand


@idea(2611)
def lr_any_encoder(t):
    """Logistic regression alone (fine C grid) on any cached encoder."""
    m = sslr.fit(t.xs, t.ys, None, [(C, None, 0.0) for C in sslr.CS_FINE], False, t.K)
    vs, ts = sslr.score(m, t.xv, None, t.yv, False), sslr.score(m, t.xt, None, t.yt, False)
    return [(vb, tb, acc, f"LR C={C:g}") for C, (vb, _), (tb, acc) in zip(sslr.CS_FINE, vs, ts)]


def readings_from(t, enc, dims=None):
    """The reference grid with the readings computed on another embedding of the same rows
    (LR stays on the task's own)."""
    if enc.startswith("minilm") and not t.name.startswith("minilm/"):
        from ideas import ref_cands
        return [(v, b, a, tag + " (MiniLM variant: MiniLM tasks only)") for v, b, a, tag in ref_cands(t)]
    rs, rv, rt = other_encoder(t, enc)
    if dims:
        rs, rv, rt = (unit(x[:, :dims]) for x in (rs, rv, rt))
    D3 = (dist(rs, rs), dist(rv, rs), dist(rt, rs))
    cand = []
    for a in BACKOFF:
        c, _ = fit_score(t, *bank(t, D3, a, rel_ladder(D3[0])), GRID16, f" a={a:g} reads {enc}{dims or ''}",
                         coef="shared")
        cand += c
    return cand


@idea(263)
def layer3_readings(t):
    """Readings on MiniLM layer-3 mean-pooled embeddings, LR on the last layer (MiniLM tasks;
    compare with 2610 on minilm, both on the CPU). Relative ladder for the new space."""
    return readings_from(t, "minilm_l3")


@idea(264)
def cls_readings(t):
    """Readings on MiniLM CLS-token embeddings, LR on mean pooling."""
    return readings_from(t, "minilm_cls")


@idea(2640)
def max_readings(t):
    """Readings on MiniLM max-pooled embeddings, LR on mean pooling."""
    return readings_from(t, "minilm_max")


@idea(267)
def matryoshka_readings(t):
    """Matryoshka encoder (mrl): readings on the first 64, 128 or 256 dimensions (chosen on
    validation), LR on all 768; compare with 2610 on mrl."""
    cand = []
    for k in (64, 128, 256):
        cand += readings_from(t, "mrl", dims=k)
    return cand


# ---------------------------------------------------------------- smaller stored sets

def subsample(t, per_class=None, total=None, seed=0):
    """Keep per_class examples of each class (or total examples, stratified at random) in the
    stored set; validation and test unchanged. Clears the readings cache."""
    rng = np.random.default_rng(seed)
    y = t.ys.cpu().numpy()
    if per_class:
        keep = np.concatenate([rng.permutation(np.flatnonzero(y == k))[:per_class] for k in range(t.K)])
    else:
        keep = rng.permutation(len(y))[:total]
    keep = torch.as_tensor(np.sort(keep))
    t.xs, t.ys = t.xs[keep], t.ys[keep]
    t.Ys = torch.nn.functional.one_hot(t.ys, t.K).double()
    t._F = {}
    return t


def ref_and_lr(t, which):
    if which == "lr":
        return IDEAS_X_LR(t)
    from ideas import reference
    return reference(t)[0]


def IDEAS_X_LR(t):
    return lr_any_encoder(t)


for _id, _kw, _which in [(2070, dict(per_class=8), "ref"), (2071, dict(per_class=8), "lr"),
                         (2072, dict(per_class=32), "ref"), (2073, dict(per_class=32), "lr"),
                         (2010, dict(total=100), "ref"), (2011, dict(total=100), "lr"),
                         (2012, dict(total=300), "ref"), (2013, dict(total=300), "lr")]:
    def _f(t, kw=_kw, which=_which):
        return ref_and_lr(subsample(t, **kw), which)
    _f.__doc__ = f"{'Reference' if _which == 'ref' else 'LR'} with the stored set cut to {_kw} (207 / 201)."
    idea(_id)(_f)


@idea(2600)
def zero_shot_start(t):
    """260: 8 examples per class plus the label names as stored examples (242's bank, w = 5);
    compare with 2070 (8 per class without names)."""
    subsample(t, per_class=8)
    from ideas import reference
    return label_bank(t, fallback=lambda t: reference(t)[0])
