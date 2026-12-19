"""Wave 2C: unions of the Wave 2B portfolios inside one exact CV5 full-data BMA engine
(ideas 6154, 617).

Wave 2B left two complementary records on BGE (research/idea_notes.md):
  6153 (Track A, + q=0.85 + Ricci diffusion)   −0.0529; vs 615 wins Wikipedia chemistry 15/15
  616  (Track C, + q=0.85 + char 3–5-grams)     −0.0576; vs 615 wins sentiment/topic/ContractNLI
and 616 vs 6153 loses Wikipedia chemistry 0/15 (no Ricci family) while winning sentiment
(−0.040), so the union of their families should keep both gains.

  6154  Track A Champion v3: 6153 + Coifman–Lafon α=1 readings (608: OPP115 5/5, HUME 3/3)
        + Tweedie residual bank τ=0.5·d₁ (611: chosen on 76/100 tasks). Single frozen encoder.
  617   Track C union: 6153 + char 3–5-gram bank (616's char95 family). One frozen encoder + CPU text.

Engine: every family is a fold-local builder (train rows → features for train and for the
evaluation rows); the same builder serves the 5 CV folds (out-of-fold log-evidence, exact
τ=1 BMA within the family) and the final refit on all stored + validation rows, so the model
whose CV evidence is weighed is exactly the model that predicts the test rows.
Family weights: softmax over log-evidence + log prior (dilution tree: priors sum to 1).
Strictly inductive: nothing is fitted on test inputs.
"""
import math

import numpy as np
import torch

import sslr
from ideas import LADDER, dist, idea, readings_d
from ideas_wave1b import _q_log
from ideas_wave2 import _active_subset, _family_bma_from_ll, _stratified_folds, _whiten_fold
from ideas_wave2b import _char_bank_pair, _fit_block_sobolev, _ricci_diffusion_pair
from ideas_x import rel_ladder, texts, unit

A = 0.003
LR_GRID = [(C, None, 0.0) for C in sslr.CS_FINE]
SOB_GRID = [(C, Cu, g2) for C in sslr.CS_READ_LOW for Cu in sslr.CU for g2 in (4.0, 20.0)]
G24 = [(C, Cu, 4.0) for C in sslr.CS_READ_LOW for Cu in sslr.CU]
B16 = [(0, 16)]
B32 = [(0, 16), (16, 32)]


class Split:
    """Train rows (x, y, Y, texts) and evaluation rows (x, texts); lazily cached features."""

    def __init__(self, x, y, K, txt, xe, txt_e):
        self.x, self.y, self.K, self.txt, self.xe, self.txt_e = x, y, K, txt, xe, txt_e
        self.Y = torch.nn.functional.one_hot(y, K).to(x.dtype)
        self._c = {}

    def get(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def dense(self):
        return self.get("dense", lambda: (
            sslr.readings(self.x, self.x, self.Y, LADDER, A, False, self_loo=True),
            sslr.readings(self.xe, self.x, self.Y, LADDER, A, False)))

    def dists(self):
        return self.get("dists", lambda: (dist(self.x, self.x), dist(self.xe, self.x)))


def _cl_readings(s, alpha=1.0):
    """Coifman–Lafon α source-density normalization (608), fold-local: the column scale
    (median q / q_j)^α uses kernel row sums over the training rows only; LOO on training rows."""
    Dk, De = s.dists()
    prior = (s.Y.sum(0) + 0.5) / (len(s.Y) + 0.5 * s.K)
    fk, fe = [], []
    for tau in LADDER:
        q = torch.exp(-Dk / float(tau)).sum(1).clamp_min(1.0)
        col = (q.median() / q) ** alpha
        for D, loo, out in ((Dk, True, fk), (De, False, fe)):
            w = torch.exp(-D / float(tau)) * col[None, :]
            if loo:
                w.fill_diagonal_(0.0)
            p = (w @ s.Y + A * prior) / (w.sum(1, keepdim=True) + A)
            out.append(torch.log(p.clamp_min(1e-12)))
    return torch.stack(fk, 2), torch.stack(fe, 2)


def _tweedie_bank(s, mult=0.5):
    """Tweedie residual bank (611), fold-local: x̂(τ) = softmax(−D/τ) @ x_train (LOO on
    training rows), r = unit(x − x̂); 16-level readings over residual distances."""
    Dk, De = s.dists()
    Dl = Dk.clone()
    Dl.fill_diagonal_(float("inf"))
    d1 = max(float(Dl.min(1).values.median()), 1e-4)
    tau = mult * d1
    rk = unit(s.x - torch.softmax(-Dl / tau, 1) @ s.x)
    re = unit(s.xe - torch.softmax(-De / tau, 1) @ s.x)
    Rk, Re = dist(rk, rk), dist(re, rk)
    taus = rel_ladder(Rk)
    return readings_d(Rk, s.Y, taus, A, loo=True), readings_d(Re, s.Y, taus, A)


def _whitened(s, kind, eps, gam):
    def f():
        wk, we = _whiten_fold(kind, s.x, s.y, s.Y, s.xe, s.K, eps, gam)
        return wk, we, (sslr.readings(wk, wk, s.Y, LADDER, A, False, self_loo=True),
                        sslr.readings(we, wk, s.Y, LADDER, A, False))
    return s.get(("w", kind), f)


def _cat(P, Q):
    return torch.cat([P[0], Q[0]], 2), torch.cat([P[1], Q[1]], 2)


# Family builders: Split → (x_train, F_train, x_eval, F_eval); F None = plain LR.
def f_lr(s):
    return s.x, None, s.xe, None


def f_dense(s):
    Fk, Fe = s.dense()
    return s.x, Fk, s.xe, Fe


def f_q85(s):
    Fk, Fe = s.dense()
    return s.x, _q_log(Fk, 0.85), s.xe, _q_log(Fe, 0.85)


def f_ricci(s):
    R = _ricci_diffusion_pair(s.x, s.Y, s.xe, s.K, a=A)
    Fk, Fe = _cat(s.dense(), R)
    return s.x, Fk, s.xe, Fe


def f_char(s):
    C = _char_bank_pair(s.txt, s.txt_e, s.Y, a=A)
    Fk, Fe = _cat(s.dense(), C)
    return s.x, Fk, s.xe, Fe


def f_cl1(s):
    Fk, Fe = _cl_readings(s, 1.0)
    return s.x, Fk, s.xe, Fe


def f_tweedie(s):
    Fk, Fe = _cat(s.dense(), _tweedie_bank(s, 0.5))
    return s.x, Fk, s.xe, Fe


def f_lda(s):
    wk, we, (Fk, Fe) = _whitened(s, "lda", 0.1, 0.5)
    return wk, Fk, we, Fe


def f_tot(s):
    wk, we, (Fk, Fe) = _whitened(s, "tot", 0.1, 0.25)
    return wk, Fk, we, Fe


# name: (builder, grid, smoothness blocks, needs texts)
FAMILIES = {
    "LR": (f_lr, LR_GRID, None, False),
    "dense": (f_dense, SOB_GRID, B16, False),
    "q85": (f_q85, G24, B16, False),
    "ricci": (f_ricci, G24, B16, False),
    "char95": (f_char, G24, B32, True),
    "cl1": (f_cl1, G24, B16, False),
    "tweedie": (f_tweedie, G24, B32, False),
    "lda": (f_lda, G24, B16, False),
    "tot": (f_tot, G24, B16, False),
}


def _fit_predict(name, s, grid):
    """Fit the family on s's training rows for every setting in grid; log-probs (G, n_eval, K)."""
    build, _, blocks, _ = FAMILIES[name]
    xk, Fk, xe, Fe = build(s)
    if Fk is None:
        m = sslr.fit(xk, s.y, None, grid, False, s.K)
        with torch.no_grad():
            return torch.log_softmax(m(xe, None), -1)
    m = _fit_block_sobolev(xk, s.y, Fk, grid, s.K, blocks)
    with torch.no_grad():
        return torch.log_softmax(m(xe, Fe), -1)


def cv5_portfolio(t, priors, label):
    """Exact stratified 5-fold CV full-data BMA over the families in priors {name: prior}."""
    if t.K < 2:
        return [(0.0, 0.0, 1.0, f"{label} (single class)")]
    assert abs(sum(priors.values()) - 1.0) < 1e-9, priors
    names = list(priors)
    xa, ya = torch.cat([t.xs, t.xv]), torch.cat([t.ys, t.yv])
    N, dev, dt = len(xa), xa.device, xa.dtype
    use_txt = any(FAMILIES[n][3] for n in names)
    if use_txt:
        ts, tv, tt = texts(t)
        ta, tt = list(ts) + list(tv), list(tt)
    else:
        ta = tt = None

    ll = {n: torch.zeros(len(FAMILIES[n][1]), dtype=dt, device=dev) for n in names}
    all_idx = np.arange(N)
    for held_np in _stratified_folds(ya.detach().cpu().numpy(), n_folds=5, seed=13):
        keep_np = np.setdiff1d(all_idx, held_np, assume_unique=True)
        if len(keep_np) < 2 or len(held_np) == 0:
            continue
        keep = torch.as_tensor(keep_np, dtype=torch.long, device=dev)
        held = torch.as_tensor(held_np, dtype=torch.long, device=dev)
        s = Split(xa[keep], ya[keep], t.K, [ta[i] for i in keep_np] if use_txt else None,
                  xa[held], [ta[i] for i in held_np] if use_txt else None)
        yh, ih = ya[held], torch.arange(len(held_np), device=dev)
        for n in names:
            ll[n] += _fit_predict(n, s, FAMILIES[n][1])[:, ih, yh].sum(1)

    bmas = {n: _family_bma_from_ll(ll[n]) for n in names}
    log_post = torch.tensor([bmas[n][0] + math.log(priors[n]) for n in names], dtype=dt, device=dev)
    W = torch.softmax(log_post, 0)

    s = Split(xa, ya, t.K, ta, t.xt, tt)
    Pt = torch.zeros(len(t.yt), t.K, dtype=dt, device=dev)
    w_used = 0.0
    for j, n in enumerate(names):
        if float(W[j]) < 1e-4:
            continue
        _, wa, ga = _active_subset(bmas[n][1], FAMILIES[n][1])
        Pt += W[j] * torch.einsum("g,gnk->nk", wa, _fit_predict(n, s, ga).exp())
        w_used += float(W[j])
    Pt = Pt / max(w_used, 1e-12)
    it = torch.arange(len(t.yt), device=dev)
    cv_bits = float(-torch.logsumexp(log_post, 0) / (N * sslr.LN2))
    tb = float(-torch.log2(Pt[it, t.yt].clamp_min(1e-12)).mean())
    acc = float((Pt.argmax(1) == t.yt).double().mean())
    top = sorted(zip(W.tolist(), names), reverse=True)
    wt = ",".join(f"{n}:{w:.2f}" for w, n in top if w >= 0.005)
    return [(cv_bits, tb, acc, f"{label} [{wt}]")]


@idea(6154)
def cv5_track_a_v3(t):
    """6153 + Coifman–Lafon α=1 (608) + Tweedie residual bank (611), single frozen encoder."""
    return cv5_portfolio(t, {"dense": 0.1, "q85": 0.1, "ricci": 0.1, "cl1": 0.1, "tweedie": 0.1,
                             "LR": 0.25, "lda": 0.125, "tot": 0.125}, "CV5-TrackA-v3")


@idea(617)
def cv5_union_6153_616(t):
    """Union of 6153 and 616: 615 families + q=0.85 + Ricci diffusion + char 3–5-gram bank."""
    return cv5_portfolio(t, {"dense": 0.1, "q85": 0.1, "ricci": 0.1, "LR": 0.25, "char95": 0.25,
                             "lda": 0.1, "tot": 0.1}, "CV5-Union")
