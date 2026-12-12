"""Tiny-LM experiments (CPU), ideas 365, 366, 369, 376, 377, 378 and 368.

Char-level 2-layer transformers (d = 128, 4 heads, context 128) trained from scratch on the
LegalBench stored texts for the same number of steps and batch size (matched compute, up to
the small extra cost of the variants). Validation bits per character on held-out LegalBench
test texts. Variants of the attention (or of the MLP for 378):

  base     softmax(q·k/√d)
  365/376  multi-temperature: Σ_j c_j softmax(s_j q·k/√d), s = (2, 1, 0.5), c learnable per head,
           initialized (0, 1, 0) (= base); signed
  366      differential attention: softmax(q1·k1) − λ softmax(q2·k2), λ learnable (Ye et al. 2024)
  378      top-2 MoE MLP with 4 experts; router softmax at one temperature vs a learnable signed
           mixture of 3 temperatures
  377      attention-sink measurement: mean attention mass on position 0 in the last layer
  369      associative recall: sequences of 32 random key→value pairs then a queried key;
           accuracy of the value after training (long-range retrieval)
  368      GPT-2 small (pretrained): per head, the effective kernel temperature τ = 2√d/(|q||k|)
           against the query's nearest-key distance d1 = 2 − 2 max cos; median τ/d1 per layer

    python3 xp_tinylm.py lm|recall|gpt2attn
"""
import json
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = pathlib.Path(__file__).parent
OUT = HERE / "results" / "xp" / "tinylm"


class Attn(nn.Module):
    def __init__(self, d, h, kind):
        super().__init__()
        self.h, self.dk, self.kind = h, d // h, kind
        n = 2 if kind == "diff" else 1
        self.qkv = nn.Linear(d, d * (2 * n + 1), bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if kind == "multi":
            self.c = nn.Parameter(torch.tensor([0.0, 1.0, 0.0]).repeat(h, 1))
            self.s = torch.tensor([2.0, 1.0, 0.5])
        if kind == "diff":
            self.lam = nn.Parameter(torch.tensor(0.5))
        self.last = None

    def forward(self, x):
        B, T, D = x.shape
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        split = lambda z: z.view(B, T, self.h, self.dk).transpose(1, 2)
        if self.kind == "diff":
            q1, q2, k1, k2, v = (split(z) for z in self.qkv(x).chunk(5, -1))
            a1 = torch.softmax((q1 @ k1.transpose(-1, -2) / math.sqrt(self.dk)).masked_fill(mask, -1e9), -1)
            a2 = torch.softmax((q2 @ k2.transpose(-1, -2) / math.sqrt(self.dk)).masked_fill(mask, -1e9), -1)
            A = a1 - self.lam * a2
        else:
            q, k, v = (split(z) for z in self.qkv(x).chunk(3, -1))
            L = (q @ k.transpose(-1, -2) / math.sqrt(self.dk)).masked_fill(mask, -1e9)
            if self.kind == "multi":
                A = sum(self.c[:, j][None, :, None, None] * torch.softmax(L * self.s[j], -1) for j in range(3))
            else:
                A = torch.softmax(L, -1)
        self.last = A.detach()
        return self.o((A @ v).transpose(1, 2).reshape(B, T, D))


class MoE(nn.Module):
    def __init__(self, d, multi):
        super().__init__()
        self.e = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(4)])
        self.r = nn.Linear(d, 4)
        self.multi = multi
        if multi:
            self.c = nn.Parameter(torch.tensor([0.0, 1.0, 0.0]))

    def forward(self, x):
        z = self.r(x)
        p = (sum(self.c[j] * torch.softmax(z * s, -1) for j, s in enumerate((2.0, 1.0, 0.5))) if self.multi
             else torch.softmax(z, -1))
        top = p.topk(2, -1)
        out = torch.zeros_like(x)
        for j in range(2):
            idx, w = top.indices[..., j], top.values[..., j:j + 1]
            for e in range(4):
                m = (idx == e)[..., None].float()
                out = out + m * w * self.e[e](x)
        return out


class Block(nn.Module):
    def __init__(self, d, h, kind, moe):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.a = Attn(d, h, kind)
        self.m = MoE(d, moe == "multi") if moe else nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.a(self.n1(x))
        return x + self.m(self.n2(x))


class LM(nn.Module):
    def __init__(self, V, kind="base", moe=None, d=128, h=4, n=2, T=128):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d, h, kind, moe) for _ in range(n)])
        self.out = nn.Linear(d, V)

    def forward(self, x):
        z = self.emb(x) + self.pos(torch.arange(x.shape[1]))[None]
        for b in self.blocks:
            z = b(z)
        return self.out(z)


def train(model, batch, steps, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for s in range(steps):
        x, y = batch()
        loss = Fn.cross_entropy(model(x).reshape(-1, model.out.out_features), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model


def lm_exp():
    tr, te = [], []
    for f in sorted((HERE / "cache" / "mteb_texts").glob("*LegalBench*.json")):
        d = json.load(open(f))
        tr += d["tr"]; te += d["te"]
    txt_tr, txt_te = "\n".join(tr)[:3_000_000], "\n".join(te)[:300_000]
    chars = sorted(set(txt_tr + txt_te))
    code = {c: i for i, c in enumerate(chars)}
    A = torch.tensor([code[c] for c in txt_tr]); B = torch.tensor([code[c] for c in txt_te])
    T, bs = 128, 32
    g = torch.Generator().manual_seed(0)

    def batch(src=A):
        i = torch.randint(0, len(src) - T - 1, (bs,), generator=g)
        x = torch.stack([src[j:j + T] for j in i]); y = torch.stack([src[j + 1:j + T + 1] for j in i])
        return x, y

    @torch.no_grad()
    def evaluate(m):
        tot, n = 0.0, 0
        for s in range(0, min(len(B), 60_000) - T - 1, T):
            x, y = B[s:s + T][None], B[s + 1:s + T + 1][None]
            tot += float(Fn.cross_entropy(m(x)[0], y[0], reduction="sum")); n += T
        sink = float(np.mean([b.a.last[..., 0].mean() for b in m.blocks[-1:]]))
        return tot / n / math.log(2), sink
    res = {}
    for name, kind, moe in (("base", "base", None), ("365_multi_temp", "multi", None), ("366_diff", "diff", None),
                            ("378_moe_single", "base", "single"), ("378_moe_multi", "base", "multi")):
        torch.manual_seed(0)
        m = train(LM(len(chars), kind, moe), batch, steps=1500)
        bpc, sink = evaluate(m)
        res[name] = {"bits_per_char": bpc, "377_sink_mass": sink}
        if kind == "multi":
            res[name]["c"] = [b.a.c.detach().tolist() for b in m.blocks]
        print(name, res[name], flush=True)
    json.dump(res, open(OUT / "lm.json", "w"), indent=1)


def recall_exp():
    """369: 32 key→value pairs (keys and values from disjoint 64-token ranges), then a query key."""
    V, P, T = 130, 32, 2 * 32 + 2
    g = torch.Generator().manual_seed(1)

    def batch(n=64):
        k = torch.stack([torch.randperm(64, generator=g)[:P] for _ in range(n)])
        v = torch.randint(64, 128, (n, P), generator=g)
        seq = torch.stack([k, v], 2).reshape(n, 2 * P)
        qi = torch.randint(0, P, (n,), generator=g)
        x = torch.cat([seq, torch.full((n, 1), 128), k[torch.arange(n), qi][:, None]], 1)
        y = torch.full_like(x, -100)
        y[:, -1] = v[torch.arange(n), qi]
        return x, y
    res = {}
    for name, kind in (("base", "base"), ("365_multi_temp", "multi"), ("366_diff", "diff")):
        torch.manual_seed(0)
        m = LM(V, kind, None, T=T)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for s in range(3000):
            x, y = batch()
            loss = Fn.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            x, y = batch(2000)
            acc = float((m(x)[:, -1].argmax(-1) == y[:, -1]).float().mean())
        res[name] = acc
        print(name, acc, flush=True)
    json.dump(res, open(OUT / "recall.json", "w"), indent=1)


def gpt2attn():
    """368: effective temperature of GPT-2 attention against the nearest-key distance."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    m = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
    d = json.load(open(HERE / "cache" / "mteb_texts" / "NewsClassification.v2.json"))
    ids = tok(" ".join(d["tr"][:40]))["input_ids"][:1024]
    cap = {}

    def hook(i):
        def f(mod, inp, out):
            cap[i] = inp[0].detach()
        return f
    hs = [b.attn.c_attn.register_forward_hook(lambda mod, inp, out, i=i: cap.__setitem__(i, out.detach()))
          for i, b in enumerate(m.transformer.h)]
    with torch.no_grad():
        m(torch.tensor(ids)[None])
    for h in hs:
        h.remove()
    res = {}
    nh, D = 12, 768
    dk = D // nh
    for i, qkv in cap.items():
        q, k, _ = qkv[0].split(D, -1)
        q = q.view(-1, nh, dk).transpose(0, 1); k = k.view(-1, nh, dk).transpose(0, 1)
        ratios = []
        for hd in range(nh):
            qq, kk = q[hd], k[hd]
            cos = Fn.normalize(qq, dim=-1) @ Fn.normalize(kk, dim=-1).T
            T_ = len(qq)
            mask = torch.tril(torch.ones(T_, T_, dtype=torch.bool))
            cos = cos.masked_fill(~mask, -2)
            d1 = (2 - 2 * cos.max(1).values)[16:]
            tau = (2 * math.sqrt(dk) / (qq.norm(dim=-1)[:, None] * kk.norm(dim=-1)[None]))
            tau_q = tau.masked_fill(~mask, float("nan")).nanmedian(1).values[16:]
            ratios.append(float((tau_q / d1.clamp_min(1e-6)).median()))
        res[f"layer{i}"] = {"median_tau_over_d1_per_head": ratios, "median": float(np.median(ratios))}
        print(i, round(float(np.median(ratios)), 3), flush=True)
    json.dump(res, open(OUT / "368_gpt2_attention.json", "w"), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    {"lm": lm_exp, "recall": recall_exp, "gpt2attn": gpt2attn}[sys.argv[1]]()
