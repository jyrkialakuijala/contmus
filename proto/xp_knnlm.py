"""kNN-LM experiments on a frozen GPT-2 small (CPU), ideas 361–364, 371–374.

Datastore: (key = final hidden state before the LM head, value = next token) over a memory
corpus. For a query h, its k = 256 nearest keys (squared L2 distance d, normalized by the
median nearest distance d1 of the memory) give readings at a ladder of temperatures,
with the LM itself as the backoff:

    p_j(w | h) = (Σ_i exp(-d_i / τ_j) [v_i = w] + a · p_LM(w | h)) / (Σ_i exp(-d_i / τ_j) + a)

  baseline   p_LM
  knnlm      the classic interpolation λ p_kNN(τ) + (1 − λ) p_LM, τ and λ tuned on validation
  362        knnlm with τ = 0.17 · d1 (no τ tuning), λ tuned
  361        log p = log p_LM + Σ_j c_j log p_j  (signed c, Σ c ≈ 1 penalty as in sslr), fitted on validation
  363        361 with c ≥ 0 (softplus): does the signed (centre-surround) shape help, and does
             a negative cold weight reduce "copy errors" (nearest value wrong, model confident in it)
  364        361 plus a gate: c scaled by σ(α + β·log(d_nn / d1)), so the LM is recovered when the
             nearest key is far
  372        frequency surround: log p_LM − β log unigram(w) (no memory), β tuned
  371        prototype datastore: keys averaged per (value, k-means cluster), 10 % of the size
  Corpora:   wiki: memory = WikiText-2 train (first M tokens), validation/test = WikiText-2 valid/test
             legal: memory = the LegalBench stored texts, validation/test = held-out LegalBench
             test texts (373: bits per byte under domain shift; 374: adding a domain memory)

    python3 xp_knnlm.py wiki|legal [--mem 200000] [--eval 20000]
"""
import argparse
import json
import pathlib

import numpy as np
import torch

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "xp" / "knnlm"
LN2 = np.log(2.0)


def lm():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    m = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
    return tok, m


@torch.no_grad()
def encode(m, ids, ctx=512, stride=256):
    """Hidden states and next-token log-probs for every position (sliding window)."""
    H, LP, Y = [], [], []
    ids = torch.as_tensor(ids)
    for s in range(0, len(ids) - 1, stride):
        a = max(0, s + stride - ctx) if s else 0
        e = min(len(ids) - 1, s + stride)
        x = ids[a:e + 1][None]
        o = m(x[:, :-1], output_hidden_states=True)
        keep = slice(s - a, e - a)
        H.append(o.hidden_states[-1][0, keep].float())
        LP.append(torch.log_softmax(o.logits[0, keep].float(), -1))
        Y.append(x[0, 1:][keep])
        if e >= len(ids) - 1:
            break
    return torch.cat(H), torch.cat(LP), torch.cat(Y)


def corpus(which, tok, mem, n_eval):
    from datasets import load_dataset
    if which == "wiki":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        tr = tok("".join(ds["train"]["text"]))["input_ids"][:mem]
        va = tok("".join(ds["validation"]["text"]))["input_ids"][:n_eval]
        te = tok("".join(ds["test"]["text"]))["input_ids"][:n_eval]
        return tr, va, te, None
    tr, he = [], []
    for f in sorted((HERE / "cache" / "mteb_texts").glob("*LegalBench*.json")):
        d = json.load(open(f))
        tr += d["tr"]; he += d["te"]
    rng = np.random.default_rng(0)
    he = [he[i] for i in rng.permutation(len(he))]
    join = lambda L: tok("\n\n".join(L))["input_ids"]
    trn = join(tr)[:mem]
    h = join(he)
    va, te = h[:n_eval], h[n_eval:2 * n_eval]
    nbytes = len("\n\n".join(he).encode()) / max(len(h), 1)       # bytes per token, for 373
    return trn, va, te, nbytes


def knn(Q, K, k, chunk=512):
    """k nearest keys (squared L2) for each query."""
    kn = (K * K).sum(1)
    D, I = [], []
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        d = (q * q).sum(1, keepdim=True) - 2 * q @ K.T + kn[None]
        v, i = torch.topk(d, k, 1, largest=False)
        D.append(v.clamp_min(0)); I.append(i)
    return torch.cat(D), torch.cat(I)


def nll(LP, y):
    """Mean bits of the true token under log-probabilities LP (n, V)."""
    return float(-LP.double().gather(1, y[:, None]).mean() / LN2)


class Sparse:
    """Multi-level readings with the LM as backoff, kept sparse: per query row the distinct
    neighbour values ("groups", ≤ k) carry kernel mass; every other word w has
    log p_j(w) = log a + log p_LM(w) − log(S_j + a)."""

    def __init__(self, D, I, V, LP, y, taus, a, d1):
        vals = V[I]                                                   # (n, k)
        sv, perm = torch.sort(vals, 1)
        first = torch.ones_like(sv, dtype=torch.bool)
        first[:, 1:] = sv[:, 1:] != sv[:, :-1]
        gid = torch.cumsum(first.long(), 1) - 1                       # group of each sorted slot
        n, k = vals.shape
        W = torch.exp(-(torch.gather(D, 1, perm) / d1)[:, None, :] / torch.tensor(taus)[None, :, None])   # (n, L, k)
        self.mass = torch.zeros(n, len(taus), k, dtype=torch.float64).scatter_add_(
            2, gid[:, None, :].expand(-1, len(taus), -1), W.double())
        self.S = W.double().sum(2)                                    # (n, L)
        self.gw = torch.zeros(n, k, dtype=torch.long).scatter_(1, gid, sv)   # group words
        self.gmask = torch.zeros(n, k, dtype=torch.bool).scatter_(1, gid, torch.ones_like(first))
        self.LPg = LP.gather(1, self.gw).double()                     # LM log-prob of group words
        self.LP = LP
        self.y = y
        self.LPy = LP.gather(1, y[:, None])[:, 0].double()
        hit = (self.gw == y[:, None]) & self.gmask
        self.yin = hit.any(1)
        self.yg = hit.double().argmax(1)
        self.a = a

    def bits(self, c, gate=None, rows=None):
        """Per-row bits of the true token under z = LP + Σ_j c_j g log p_j."""
        r = slice(None) if rows is None else rows
        c = c.double()
        cg = c[None, :] * (gate.double()[:, None] if gate is not None else 1.0)    # (n, L)
        Cn = cg.sum(1)                                                 # (n,)
        la = np.log(self.a)
        logS = torch.log(self.S[r] + self.a)                          # (n, L)
        B = (cg * (la - logS)).sum(1)                                 # constant of non-group words
        LP = self.LP[r].double()
        A = torch.logsumexp((1 + Cn)[:, None] * LP, 1)                # all words, non-group form
        LPg = self.LPg[r]
        zg_non = (1 + Cn)[:, None] * LPg                              # group words in non-group form
        logp_g = torch.log(self.mass[r] + self.a * LPg.exp()[:, None, :]) - logS[:, :, None]   # (n, L, k)
        zg = LPg + (cg[:, :, None] * logp_g).sum(1)                   # (n, k)
        m = self.gmask[r]
        neg = torch.tensor(-1e30, dtype=torch.float64)
        sub = torch.logsumexp(torch.where(m, zg_non, neg), 1)         # group words' share of A
        rest = A + torch.log1p(-torch.exp((sub - A).clamp_max(-1e-12)))
        logZ = torch.logaddexp(rest + B, torch.logsumexp(torch.where(m, zg, neg), 1))
        zy = torch.where(self.yin[r], zg.gather(1, self.yg[r][:, None])[:, 0], (1 + Cn) * self.LPy[r] + B)
        return (logZ - zy) / LN2


def fit_c(sp, L, sign=True, gate_feat=None, steps=80):
    """c (and gate α, β) fitted on the validation rows by L-BFGS on mean bits."""
    u = torch.full((L,), 0.0 if sign else -4.0, dtype=torch.float64, requires_grad=True)
    g = torch.tensor([4.0, 0.0], dtype=torch.float64, requires_grad=True)
    params = [u] + ([g] if gate_feat is not None else [])
    opt = torch.optim.LBFGS(params, max_iter=steps, line_search_fn="strong_wolfe")
    cvec = lambda: u if sign else torch.nn.functional.softplus(u)

    def closure():
        opt.zero_grad()
        gate = torch.sigmoid(g[0] + g[1] * gate_feat) if gate_feat is not None else None
        loss = sp.bits(cvec(), gate).mean()
        loss.backward()
        return loss
    opt.step(closure)
    return cvec().detach(), g.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=["wiki", "legal"])
    ap.add_argument("--mem", type=int, default=200_000)
    ap.add_argument("--eval", type=int, default=6_000)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    tok, m = lm()
    tr, va, te, bpt = corpus(args.corpus, tok, args.mem, args.eval)
    Hm, _, Ym = encode(m, tr)
    Hv, LPv, Yv = encode(m, va)
    Ht, LPt, Yt = encode(m, te)
    k = 256
    Dm, _ = knn(Hm[:5000], Hm, 2)
    d1 = float(Dm[:, 1].median())                                 # median nearest-other distance
    Dv, Iv = knn(Hv, Hm, k)
    Dt, It = knn(Ht, Hm, k)
    res = {"corpus": args.corpus, "mem_tokens": len(Ym), "eval_tokens": len(Yt), "d1": d1}
    res["lm"] = nll(LPt, Yt)

    # classic kNN-LM: p_knn(τ) = softmax over neighbours, interpolate with λ
    def pknn(D, I, tau):
        w = torch.softmax(-(D / d1) / tau, 1)
        p = torch.zeros(len(D), LPt.shape[1])
        p.scatter_add_(1, Ym[I], w)
        return p

    best = (1e9, None)
    for tau in (0.05, 0.1, 0.17, 0.3, 0.5, 1.0, 2.0):
        pv = pknn(Dv, Iv, tau)
        for lam in (0.05, 0.1, 0.2, 0.3, 0.5):
            b = nll(torch.log(lam * pv + (1 - lam) * LPv.exp()), Yv)
            if b < best[0]:
                best = (b, (tau, lam))
    tau, lam = best[1]
    res["knnlm"] = nll(torch.log(lam * pknn(Dt, It, tau) + (1 - lam) * LPt.exp()), Yt)
    res["knnlm_tau_lambda"] = [tau, lam]
    # 362: τ fixed at 0.17 (in d1 units), λ tuned
    best = (1e9, None)
    pv = pknn(Dv, Iv, 0.17)
    for lam in (0.05, 0.1, 0.2, 0.3, 0.5):
        b = nll(torch.log(lam * pv + (1 - lam) * LPv.exp()), Yv)
        best = min(best, (b, lam))
    res["362_knnlm_tau017"] = nll(torch.log(best[1] * pknn(Dt, It, 0.17) + (1 - best[1]) * LPt.exp()), Yt)

    # 361 / 363 / 364: multi-scale readings with the LM as backoff
    taus = [0.17 * 2.0 ** (h / 2) for h in range(-6, 5)]           # 11 half-octave levels around 0.17
    L = len(taus)
    a = 1.0
    spv = Sparse(Dv, Iv, Ym, LPv, Yv, taus, a, d1)
    spt = Sparse(Dt, It, Ym, LPt, Yt, taus, a, d1)
    feat_v = torch.log(Dv[:, 0] / d1 + 1e-9).double()
    feat_t = torch.log(Dt[:, 0] / d1 + 1e-9).double()
    for name, sign, gate in (("361_signed", True, False), ("363_nonneg", False, False), ("364_gated", True, True)):
        c, g = fit_c(spv, L, sign=sign, gate_feat=feat_v if gate else None)
        gt = torch.sigmoid(g[0] + g[1] * feat_t) if gate else None
        with torch.no_grad():
            bits = spt.bits(c, gt)
        res[name] = float(bits.mean())
        res[name + "_c"] = c.tolist()
        if gate:
            res[name + "_gate"] = g.tolist()
        if name in ("361_signed", "363_nonneg"):                  # copy errors (363)
            wrong = Ym[It[:, 0]] != Yt
            res[name + "_copy_err_bits"] = float(bits[wrong].mean())
    res["lm_copy_err_bits"] = float((-LPt.gather(1, Yt[:, None])[:, 0] / LN2)[Ym[It[:, 0]] != Yt].mean())

    # 372: frequency surround, log p_LM − β log unigram
    uni = torch.bincount(Ym, minlength=LPt.shape[1]).double() + 1.0
    lu = torch.log(uni / uni.sum()).float()
    best = (1e9, 0.0)
    for beta in (0.0, 0.05, 0.1, 0.2, 0.3):
        best = min(best, (nll(torch.log_softmax(LPv - beta * lu, -1), Yv), beta))
    res["372_freq_surround"] = nll(torch.log_softmax(LPt - best[1] * lu, -1), Yt)
    res["372_beta"] = best[1]
    # 371: prototype datastore, 10 %: average keys of the same value within random groups of 10
    order = torch.argsort(Ym * 1000 + torch.randint(0, 1000, (len(Ym),)))
    grp = torch.arange(len(Ym)) // 10
    Kp = torch.zeros(int(grp.max()) + 1, Hm.shape[1]).index_add_(0, grp, Hm[order])
    cnt = torch.bincount(grp).float()[:, None]
    Kp = Kp / cnt
    Vp = Ym[order][::10][: len(Kp)]
    Dtp, Itp = knn(Ht, Kp, k)
    Dvp, Ivp = knn(Hv, Kp, k)
    Ysave = Ym
    Ym = Vp
    best = (1e9, None)
    for tau_ in (0.1, 0.17, 0.3, 0.5, 1.0):
        pv = pknn(Dvp, Ivp, tau_)
        for lam_ in (0.05, 0.1, 0.2, 0.3):
            best = min(best, (nll(torch.log(lam_ * pv + (1 - lam_) * LPv.exp()), Yv), (tau_, lam_)))
    res["371_prototypes_knnlm"] = nll(torch.log(best[1][1] * pknn(Dtp, Itp, best[1][0]) + (1 - best[1][1]) * LPt.exp()), Yt)
    Ym = Ysave
    if bpt:
        res["bytes_per_token"] = bpt
        for k_ in list(res):
            if isinstance(res[k_], float) and k_ not in ("d1", "bytes_per_token") and not k_.endswith("_beta"):
                res[k_ + "_bpb"] = res[k_] / bpt
    json.dump(res, open(OUT / f"{args.corpus}.json", "w"), indent=1)
    print(json.dumps({k_: v for k_, v in res.items() if not isinstance(v, list)}, indent=0))


if __name__ == "__main__":
    main()
