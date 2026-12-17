"""Combinations of the single-idea winners (research/idea_notes.md), added one at a time so each
step's contribution can be read off against the previous one:

  500  269 (BGE + MiniLM: LR on both embeddings, two dense banks) + 95 (character 3–5-gram bank)
  501  500 + 270 (ColBERT-style MaxSim bank over 32 MiniLM token vectors)
  502  501 + 234 (label spreading over stored + validation + test as one more column)
  503  502 with 93's own-encoder LR instead of 269's concatenated LR (isolates the BGE concat-LR loss)
  504  503 with per-bank excess-surround penalty (avoids shared-c dilution across banks)
  505  exact full-grid BMA across LR + 7 specialized bank families (ref, 93, 269, 95, 270, 234, 278)
  506  exact full-grid BMA across per-bank multi-bank (own & concat LR), LR, and 278 shrunk whitening
  507  strictly inductive 504 (own-LR, per-bank penalty, 93+95+270 — no transductive 234)
  508  strictly inductive 505 (full-grid BMA over LR + ref + 93 + 269 + 95 + 270 + 278 — no 234)

All banks in 500–503 share one c under the reference level penalty; 504 replaces it with a per-bank
penalty; 505–506 use exact validation-likelihood BMA at a = 0.003 (validated on 90000).
"""
import math

import numpy as np
import torch

import sslr
from ideas import BACKOFF, GRID16, LADDER, dist, idea, with_penalty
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


def per_bank_penalty(sizes):
    """Per-bank excess-surround penalty: keeps R·(Σc − 1)² globally, keeps each bank's net
    sum s_b ≥ 0 via R·Σ_b max(−s_b, 0)² (preventing inter-bank +M/−M cancellation), and
    penalizes each multi-column bank's contrast (Σ_{j∈b}|c_j| − T·|s_b|)² separately so an
    unused bank shrinks to zero while active banks share full surround capacity."""
    def pen(self, target):
        if self.c is None or self.fixed:
            return 0.0
        c = self.c if not self.shared else self.c[:, None, :]
        out = sslr.SUM_RATIO * ((c.sum(-1) - 1.0) ** 2).sum(1)
        i = 0
        for L in sizes:
            cb = c[:, :, i:i + L]
            i += L
            sb = cb.sum(-1)
            out = out + sslr.SUM_RATIO * (torch.relu(-sb) ** 2).sum(1)
            to_zero = (cb * cb).sum((1, 2))
            if L == 1:
                # A 1-column bank (e.g. 234) cannot have negative surround (|c| == |Σc|);
                # only apply the T = 0 shrinkage-to-zero term.
                out = out + torch.where(target > 0, torch.zeros_like(to_zero), to_zero)
                continue
            abs_s = torch.sqrt(sb * sb + 1e-6)
            ab = torch.sqrt(cb * cb + 1e-6).sum(-1)
            to_size = ((ab - target[:, None] * abs_s) ** 2).sum(1)
            out = out + torch.where(target > 0, to_size, to_zero)
        return out
    return pen


def _other_enc_data(t):
    mine = "minilm" if t.name.startswith("minilm/") else ""
    other = "" if mine else "minilm"
    os_, ov, ot = (unit(x) for x in other_encoder(t, other))
    D_other = (dist(os_, os_), dist(ov, os_), dist(ot, os_))
    return (os_, ov, ot), D_other


def combined(t, extra, tag, concat_lr=True, per_bank=False):
    """Multi-bank SSLR over own encoder + other encoder + extra banks/columns.
    concat_lr=True uses 269's concatenated LR; False keeps 93's own-encoder LR.
    per_bank=True replaces the shared level_penalty with per_bank_penalty."""
    (os_, ov, ot), D_other = _other_enc_data(t)
    banks = [d for d in extra if isinstance(d, tuple)]
    cols = [c for c in extra if callable(c)]
    own = {a: t.F(a) for a in BACKOFF}               # dense readings on the task's own encoder
    xs, xv, xt = t.xs, t.xv, t.xt
    if concat_lr:
        t.xs, t.xv, t.xt = (torch.cat([p, q], 1) / np.sqrt(2) for p, q in ((xs, os_), (xv, ov), (xt, ot)))

    sizes = []

    def F(a):
        parts = [own[a], bank(t, D_other, a, LADDER)] + [bank(t, D, a) for D in banks] + [c(a) for c in cols]
        if not sizes:
            sizes.extend(p[0].shape[2] for p in parts)
        return tuple(torch.cat([p[i] for p in parts], 2) for i in range(3))

    pen = (lambda self, target: per_bank_penalty(sizes)(self, target)) if per_bank else sslr.SSLR.level_penalty
    try:
        return with_penalty(t, pen, tag, F=F)
    finally:
        t.xs, t.xv, t.xt = xs, xv, xt


def _fit_bma_family(x_tr, y_tr, F_tr, x_v, y_v, F_v, x_t, F_t, grid, K, name, pen=None):
    """Fit one model family's grid and return (name, log_evidence, Pv_bma, Pt_bma).
    Exact marginal likelihood under uniform prior 1/G over the grid; combining families via
    softmax(log_evidence) equals flat BMA with equal prior mass per family."""
    old = sslr.SSLR.level_penalty
    if pen is not None:
        sslr.SSLR.level_penalty = pen
    try:
        kw = {"coef": "shared"} if F_tr is not None else {}
        m = sslr.fit(x_tr, y_tr, F_tr, grid, False, K, **kw)
    finally:
        sslr.SSLR.level_penalty = old
    with torch.no_grad():
        pv = torch.softmax(m(x_v, F_v), -1)
        pt = torch.softmax(m(x_t, F_t), -1)
        iv = torch.arange(len(y_v))
        ll = torch.log(pv[:, iv, y_v].clamp_min(1e-12)).sum(1)
        log_z = float(torch.logsumexp(ll, 0) - math.log(len(grid)))
        w = torch.softmax(ll, 0)
        Pv = torch.einsum("g,gnk->nk", w, pv)
        Pt = torch.einsum("g,gnk->nk", w, pt)
    return name, log_z, Pv, Pt


def _combine_bma(families, yv, yt, prefix):
    """Combine per-family BMA predictions by exact Bayes rule (τ = 1, equal family prior)."""
    lz = torch.tensor([f[1] for f in families])
    W = torch.softmax(lz, 0)
    Pv = sum(w * f[2] for w, f in zip(W, families))
    Pt = sum(w * f[3] for w, f in zip(W, families))
    vb = float(-torch.log2(Pv[torch.arange(len(yv)), yv].clamp_min(1e-12)).mean())
    tb = float(-torch.log2(Pt[torch.arange(len(yt)), yt].clamp_min(1e-12)).mean())
    acc = float((Pt.argmax(1) == yt).double().mean())
    top = sorted(((float(w), f[0]) for w, f in zip(W, families)), reverse=True)[:3]
    wt = ",".join(f"{n}:{w:.2f}" for w, n in top if w >= 0.01)
    return [(vb, tb, acc, f"{prefix} [{wt}]")]


def _merge_bma_families(fams, name):
    """Merge equal-sized sub-grids into one family by exact marginal likelihood, so a
    multi-ε family (like 278) receives the same 1/F prior mass as single-grid families."""
    lz = torch.tensor([f[1] for f in fams])
    log_z = float(torch.logsumexp(lz, 0) - math.log(len(fams)))
    W = torch.softmax(lz, 0)
    Pv = sum(w * f[2] for w, f in zip(W, fams))
    Pt = sum(w * f[3] for w, f in zip(W, fams))
    return name, log_z, Pv, Pt


def _whitened_families(t, a=0.003):
    """278's shrunk-whitened SSLR family (ε ∈ {1.0, 0.1} merged by exact BMA) at backoff a."""
    mu = t.xs.mean(0)
    C = torch.cov((t.xs - mu).T)
    ev, V = torch.linalg.eigh(C)
    out = []
    for eps in (1.0, 0.1):
        Wm = V @ torch.diag((ev.clamp_min(0) + eps * ev.mean()) ** -0.5) @ V.T
        ws, wv, wt = (unit((x - mu) @ Wm) for x in (t.xs, t.xv, t.xt))
        Fs = sslr.readings(ws, ws, t.Ys, LADDER, a, False, self_loo=True)
        Fv = sslr.readings(wv, ws, t.Ys, LADDER, a, False)
        Ft = sslr.readings(wt, ws, t.Ys, LADDER, a, False)
        out.append(_fit_bma_family(ws, t.ys, Fs, wv, t.yv, Fv, wt, Ft, GRID16, t.K, f"278(ε={eps:g})"))
    return [_merge_bma_families(out, "278")]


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


@idea(503)
def combo_own_lr(t):
    """502 with 93's own-encoder LR instead of 269's concatenated LR (isolates BGE concat-LR loss)."""
    return combined(t, [char_d3(t), maxsim_d3(t), label_prop_cols(t)], " 93+95+270+234", concat_lr=False)


@idea(504)
def combo_per_bank(t):
    """503 with per-bank excess-surround penalty (avoids shared-c dilution across banks)."""
    return combined(t, [char_d3(t), maxsim_d3(t), label_prop_cols(t)], " 93+95+270+234 per-bank",
                    concat_lr=False, per_bank=True)


@idea(505)
def combo_portfolio_bma(t):
    """Exact full-grid BMA (τ = 1, a = 0.003) across LR + 7 specialized winning bank families:
    ref, 93 (+other bank), 269 (+concat LR), 95 (+char), 270 (+MaxSim), 234 (+label spreading),
    and 278 (shrunk whitening ε ∈ {1, 0.1})."""
    a = 0.003
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    own = t.F(a)
    (os_, ov, ot), D_other = _other_enc_data(t)
    cs, cv, ct = (torch.cat([p, q], 1) / np.sqrt(2) for p, q in ((t.xs, os_), (t.xv, ov), (t.xt, ot)))
    cat2 = lambda B: tuple(torch.cat([own[i], B[i]], 2) for i in range(3))

    fams = [
        _fit_bma_family(t.xs, t.ys, None, t.xv, t.yv, None, t.xt, None, lr_grid, t.K, "LR"),
        _fit_bma_family(t.xs, t.ys, own[0], t.xv, t.yv, own[1], t.xt, own[2], GRID16, t.K, "ref"),
    ]
    F_oth = cat2(bank(t, D_other, a, LADDER))
    fams.append(_fit_bma_family(t.xs, t.ys, F_oth[0], t.xv, t.yv, F_oth[1], t.xt, F_oth[2], GRID16, t.K, "93"))
    fams.append(_fit_bma_family(cs, t.ys, F_oth[0], cv, t.yv, F_oth[1], ct, F_oth[2], GRID16, t.K, "269"))
    for name, B in [("95", bank(t, char_d3(t), a)), ("270", bank(t, maxsim_d3(t), a)),
                    ("234", label_prop_cols(t)(a))]:
        Fb = cat2(B)
        fams.append(_fit_bma_family(t.xs, t.ys, Fb[0], t.xv, t.yv, Fb[1], t.xt, Fb[2], GRID16, t.K, name))
    fams += _whitened_families(t, a)
    return _combine_bma(fams, t.yv, t.yt, "portfolio-BMA")


@idea(506)
def combo_all_bma(t):
    """Exact full-grid BMA (τ = 1, a = 0.003) uniting per-bank multi-bank SSLR (own LR and
    concat LR) with plain LR and 278 shrunk whitening (ε ∈ {1, 0.1})."""
    a = 0.003
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    own = t.F(a)
    (os_, ov, ot), D_other = _other_enc_data(t)
    cs, cv, ct = (torch.cat([p, q], 1) / np.sqrt(2) for p, q in ((t.xs, os_), (t.xv, ov), (t.xt, ot)))
    parts = [own, bank(t, D_other, a, LADDER), bank(t, char_d3(t), a),
             bank(t, maxsim_d3(t), a), label_prop_cols(t)(a)]
    sizes = [p[0].shape[2] for p in parts]
    Fall = tuple(torch.cat([p[i] for p in parts], 2) for i in range(3))
    pen = per_bank_penalty(sizes)

    fams = [
        _fit_bma_family(t.xs, t.ys, None, t.xv, t.yv, None, t.xt, None, lr_grid, t.K, "LR"),
        _fit_bma_family(t.xs, t.ys, Fall[0], t.xv, t.yv, Fall[1], t.xt, Fall[2], GRID16, t.K, "504-own", pen=pen),
        _fit_bma_family(cs, t.ys, Fall[0], cv, t.yv, Fall[1], ct, Fall[2], GRID16, t.K, "504-cat", pen=pen),
    ]
    fams += _whitened_families(t, a)
    return _combine_bma(fams, t.yv, t.yt, "all-BMA")


@idea(507)
def combo_per_bank_inductive(t):
    """Strictly inductive 504: own-encoder LR + 93 + 95 + 270 with per-bank penalty (no transductive 234)."""
    return combined(t, [char_d3(t), maxsim_d3(t)], " 93+95+270 inductive per-bank",
                    concat_lr=False, per_bank=True)


@idea(508)
def combo_portfolio_bma_inductive(t):
    """Strictly inductive 505: exact full-grid BMA (τ = 1, a = 0.003) across LR + 6 inductive
    families (ref, 93, 269, 95, 270, 278) without transductive label spreading (234)."""
    a = 0.003
    lr_grid = [(C, None, 0.0) for C in sslr.CS_FINE]
    own = t.F(a)
    (os_, ov, ot), D_other = _other_enc_data(t)
    cs, cv, ct = (torch.cat([p, q], 1) / np.sqrt(2) for p, q in ((t.xs, os_), (t.xv, ov), (t.xt, ot)))
    cat2 = lambda B: tuple(torch.cat([own[i], B[i]], 2) for i in range(3))

    fams = [
        _fit_bma_family(t.xs, t.ys, None, t.xv, t.yv, None, t.xt, None, lr_grid, t.K, "LR"),
        _fit_bma_family(t.xs, t.ys, own[0], t.xv, t.yv, own[1], t.xt, own[2], GRID16, t.K, "ref"),
    ]
    F_oth = cat2(bank(t, D_other, a, LADDER))
    fams.append(_fit_bma_family(t.xs, t.ys, F_oth[0], t.xv, t.yv, F_oth[1], t.xt, F_oth[2], GRID16, t.K, "93"))
    fams.append(_fit_bma_family(cs, t.ys, F_oth[0], cv, t.yv, F_oth[1], ct, F_oth[2], GRID16, t.K, "269"))
    for name, B in [("95", bank(t, char_d3(t), a)), ("270", bank(t, maxsim_d3(t), a))]:
        Fb = cat2(B)
        fams.append(_fit_bma_family(t.xs, t.ys, Fb[0], t.xv, t.yv, Fb[1], t.xt, Fb[2], GRID16, t.K, name))
    fams += _whitened_families(t, a)
    return _combine_bma(fams, t.yv, t.yt, "portfolio-BMA-inductive")
