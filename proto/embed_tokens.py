"""Per-text representations beyond one vector, for the X ideas, in cache/mteb_tok/<key>/<task>.npz
with rows in the order of the texts json (train ++ test):

  tokens   270  MiniLM contextual token vectors, 32 evenly spaced non-special tokens, unit, fp16 (n, 32, 384)
  chunks   271  MiniLM vectors of 128-token chunks, up to 8 per text, unit, fp16 (n, 8, 384) + count
  augs     189/272  MiniLM vectors of 4 word-dropout copies (15 % of words, seeds 0–3), unit (n, 4, 384)
  splade   276  SPLADE (naver/splade-cocondenser-ensembledistil) term weights, top 256 per text
  nli      184  NLI cross-encoder logits (contradiction, entailment, neutral) of (text, task description)
  diff     183  MiniLM vector of the words of a text missing from its nearest other text (BGE cosine,
                over the whole pool; a transductive diff that uses no labels)

    python3 embed_tokens.py KEY [--device cuda]
"""
import argparse
import difflib
import json
import pathlib

import numpy as np
import torch

HERE = pathlib.Path(__file__).parent
TEXTS = HERE / "cache" / "mteb_texts"
OUT = HERE / "cache" / "mteb_tok"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def unit(x, axis=-1):
    return x / np.linalg.norm(x, axis=axis, keepdims=True).clip(1e-12)


class Mini:
    def __init__(self, device):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MINILM)
        self.m = AutoModel.from_pretrained(MINILM).to(device).eval()
        if device == "cuda":
            self.m = self.m.half()
        self.device = device

    @torch.no_grad()
    def hidden(self, texts, max_length=256):
        b = self.tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
        return self.m(**b).last_hidden_state.float(), b["attention_mask"]

    def mean(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            h, m = self.hidden(texts[i:i + bs])
            out.append(((h * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu().numpy())
        return unit(np.concatenate(out))


def tokens(texts, args):
    mm = Mini(args.device)
    out = np.zeros((len(texts), 32, 384), dtype=np.float16)
    for i in range(0, len(texts), 32):
        h, m = mm.hidden(texts[i:i + 32])
        for r in range(h.shape[0]):
            n = int(m[r].sum())
            pos = np.unique(np.linspace(1, max(n - 2, 1), 32).round().astype(int))    # skip [CLS]/[SEP]
            v = unit(h[r, pos].cpu().numpy())
            out[i + r, :len(v)] = v
            out[i + r, len(v):] = v[-1]                                            # pad by repeating
    return {"x": out}


def chunks(texts, args):
    mm = Mini(args.device)
    tok = mm.tok
    out = np.zeros((len(texts), 8, 384), dtype=np.float16)
    cnt = np.zeros(len(texts), dtype=np.int16)
    for i, s in enumerate(texts):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        parts = [tok.decode(ids[j:j + 128]) for j in range(0, max(len(ids), 1), 128)][:8] or [s]
        v = mm.mean(parts)
        out[i, :len(v)] = v
        out[i, len(v):] = v[-1]
        cnt[i] = len(v)
    return {"x": out, "n": cnt}


def augs(texts, args):
    mm = Mini(args.device)
    out = np.zeros((len(texts), 4, 384), dtype=np.float32)
    for s in range(4):
        rng = np.random.default_rng(s)
        aug = []
        for t in texts:
            w = t.split()
            keep = [x for x in w if rng.random() > 0.15] or w[:1]
            aug.append(" ".join(keep))
        out[:, s] = mm.mean(aug)
    return {"x": out}


def splade(texts, args):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    name = "naver/splade-cocondenser-ensembledistil"
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForMaskedLM.from_pretrained(name).to(args.device).eval()
    if args.device == "cuda":
        m = m.half()
    idx = np.zeros((len(texts), 256), dtype=np.int32)
    val = np.zeros((len(texts), 256), dtype=np.float16)
    with torch.no_grad():
        for i in range(0, len(texts), 8):
            b = tok(texts[i:i + 8], padding=True, truncation=True, max_length=256, return_tensors="pt").to(args.device)
            lg = m(**b).logits.float()
            w = (torch.log1p(torch.relu(lg)) * b["attention_mask"][..., None]).max(1).values   # (b, V)
            v, j = torch.topk(w, 256, 1)
            idx[i:i + len(v)] = j.cpu().numpy(); val[i:i + len(v)] = v.cpu().numpy()
    return {"idx": idx, "val": val}


def nli(texts, args, task):
    import mteb
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    hyp = mteb.get_task(task).metadata.description.strip()
    name = "cross-encoder/nli-deberta-v3-small"
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForSequenceClassification.from_pretrained(name).to(args.device).eval()
    if args.device == "cuda":
        m = m.half()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 8):
            b = tok(texts[i:i + 8], [hyp] * len(texts[i:i + 8]), padding=True, truncation=True,
                    max_length=512, return_tensors="pt").to(args.device)
            out.append(m(**b).logits.float().cpu().numpy())
    return {"x": np.concatenate(out)}


def diff(texts, args, task):
    d = np.load(HERE / "cache" / "mteb" / f"{task}.npz")
    X = np.concatenate([d["xtr"], d["xte"]])
    S = X @ X.T
    np.fill_diagonal(S, -2)
    nn = S.argmax(1)
    rest = []
    for i, s in enumerate(texts):
        a, b = s.split(), texts[nn[i]].split()
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        keep = [w for tag, i1, i2, _, _ in sm.get_opcodes() if tag in ("replace", "delete") for w in a[i1:i2]]
        rest.append(" ".join(keep) or s)
    return {"x": Mini(args.device).mean(rest)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=["tokens", "chunks", "augs", "splade", "nli", "diff"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tasks", default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    (OUT / args.key).mkdir(parents=True, exist_ok=True)
    names = args.tasks.split(",") if args.tasks else sorted(p.stem for p in TEXTS.glob("*.json") if not p.stem.startswith("_"))
    for name in names:
        out = OUT / args.key / f"{name}.npz"
        if out.exists():
            continue
        if args.key == "nli" and "ContractNLI" not in name:
            continue
        d = json.load(open(TEXTS / f"{name}.json"))
        texts = d["tr"] + d["te"]
        f = globals()[args.key]
        r = f(texts, args, name) if args.key in ("nli", "diff") else f(texts, args)
        np.savez_compressed(out, **r)
        print(args.key, name, {k: v.shape for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
