"""Ideas 375 and 380, after xp_knnlm.py wiki (uses its fitted signed c, 361):

  375  speculative decoding: GPT-2 small as the draft for GPT-2 medium on WikiText-2 test
       text (teacher-forced): greedy agreement argmax(draft) = argmax(target), and the
       expected acceptance Σ_w min(p_draft, p_target) of speculative sampling, for the plain
       draft and the draft with the multi-scale datastore readings.
  380  memorization: 30 greedy continuations of 48 tokens from WikiText-2 test prompts, plain
       GPT-2 small against GPT-2 small + readings; share of generated 8-grams found verbatim in
       the datastore text.

    python3 xp_spec.py [--mem 200000]
"""
import argparse
import json
import pathlib

import numpy as np
import torch

import xp_knnlm as K

HERE = pathlib.Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", type=int, default=200_000)
    ap.add_argument("--eval", type=int, default=4_000)
    args = ap.parse_args()
    torch.set_num_threads(4)
    from transformers import AutoModelForCausalLM
    res0 = json.load(open(K.OUT / "wiki.json"))
    c = torch.tensor(res0["361_signed_c"], dtype=torch.float64)
    tok, m = K.lm()
    big = AutoModelForCausalLM.from_pretrained("openai-community/gpt2-medium").eval()
    tr, va, te, _ = K.corpus("wiki", tok, args.mem, args.eval)
    Hm, _, Ym = K.encode(m, tr)
    Ht, LPt, Yt = K.encode(m, te)
    _, LPb, _ = K.encode(big, te)
    Dm, _ = K.knn(Hm[:5000], Hm, 2)
    d1 = float(Dm[:, 1].median())
    Dt, It = K.knn(Ht, Hm, 256)
    taus = [0.17 * 2.0 ** (h / 2) for h in range(-6, 5)]
    sp = K.Sparse(Dt, It, Ym, LPt, Yt, taus, 1.0, d1)

    # the draft's full distribution with readings: z = LP + Σ c_j log p_j, dense per row batch
    def draft_full(rows):
        z = LPt[rows].double().clone()
        Cn = c.sum()
        logS = torch.log(sp.S[rows] + 1.0)                       # (r, L)
        B = (c[None] * (0.0 - logS)).sum(1)                       # log a = 0 for a = 1
        z = (1 + Cn) * z + B[:, None]
        logp_g = torch.log(sp.mass[rows] + LPt[rows].double().gather(1, sp.gw[rows]).exp()[:, None, :]) - logS[:, :, None]
        zg = LPt[rows].double().gather(1, sp.gw[rows]) + (c[None, :, None] * logp_g).sum(1)
        zg = torch.where(sp.gmask[rows], zg, z.gather(1, sp.gw[rows]))
        z.scatter_(1, sp.gw[rows], zg)
        return torch.log_softmax(z, -1)
    res = {}
    agree = {"plain": 0, "readings": 0}
    acc = {"plain": 0.0, "readings": 0.0}
    n = len(Yt)
    for s in range(0, n, 500):
        rows = torch.arange(s, min(s + 500, n))
        pt = LPb[rows].exp().double()
        for name, lp in (("plain", LPt[rows].double()), ("readings", draft_full(rows))):
            agree[name] += int((lp.argmax(1) == pt.argmax(1)).sum())
            acc[name] += float(torch.minimum(lp.exp(), pt).sum(1).sum())
    for k in agree:
        res[f"375_greedy_agreement_{k}"] = agree[k] / n
        res[f"375_expected_acceptance_{k}"] = acc[k] / n
    print(res, flush=True)

    # 380: greedy continuations, plain vs readings (readings applied at each generated step)
    mem_ids = torch.as_tensor(tr)
    grams = set(tuple(mem_ids[i:i + 8].tolist()) for i in range(len(mem_ids) - 8))
    g = torch.Generator().manual_seed(0)
    starts = torch.randint(0, len(te) - 100, (30,), generator=g)
    out = {}
    for name in ("plain", "readings"):
        hit, tot = 0, 0
        for st in starts.tolist():
            ids = list(te[st:st + 32])
            with torch.no_grad():
                for _ in range(48):
                    o = m(torch.tensor(ids[-256:])[None], output_hidden_states=True)
                    lp = torch.log_softmax(o.logits[0, -1].float(), -1)
                    if name == "readings":
                        h = o.hidden_states[-1][0, -1:].float()
                        D1, I1 = K.knn(h, Hm, 256)
                        s1 = K.Sparse(D1, I1, Ym, lp[None], torch.zeros(1, dtype=torch.long), taus, 1.0, d1)
                        z = lp.double().clone()
                        Cn = c.sum()
                        logS = torch.log(s1.S[0] + 1.0)
                        z = (1 + Cn) * z + (c * (0.0 - logS)).sum()
                        lpg = torch.log(s1.mass[0] + lp.double()[s1.gw[0]].exp()[None, :]) - logS[:, None]
                        zg = lp.double()[s1.gw[0]] + (c[:, None] * lpg).sum(0)
                        zg = torch.where(s1.gmask[0], zg, z[s1.gw[0]])
                        z[s1.gw[0]] = zg
                        lp = z
                    ids.append(int(lp.argmax()))
            gen = ids[32:]
            for i in range(len(gen) - 7):
                tot += 1
                hit += tuple(gen[i:i + 8]) in grams
        out[name] = hit / max(tot, 1)
    res["380_copied_8gram_share_plain"] = out["plain"]
    res["380_copied_8gram_share_readings"] = out["readings"]
    json.dump(res, open(K.OUT / "spec_copy.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
