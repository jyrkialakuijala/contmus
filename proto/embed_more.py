"""Re-encode the recovered MTEB texts (cache/mteb_texts) with other encoders or variants,
into cache/mteb/<key>/<task>.npz with the same rows and labels as the BGE cache, so every
harness idea runs on them as <key>/<task>.

    python3 embed_more.py KEY [--device cuda] [--tasks a,b]

Keys: mpnet, e5, gte, legalbert, minilm_cls, minilm_max, minilm_l3, minilm_int8,
minilm_fp16, bge_instr (task description as instruction), bge_chunk (mean over
512-token chunks of the whole text), mrl (Matryoshka mpnet).
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).parent
CACHE = HERE / "cache" / "mteb"
TEXTS = HERE / "cache" / "mteb_texts"

ST = {"mpnet": "sentence-transformers/all-mpnet-base-v2",
      "e5": "intfloat/e5-small-v2",
      "gte": "thenlper/gte-small",
      "legalbert": "nlpaueb/legal-bert-base-uncased",
      "mrl": "tomaarsen/mpnet-base-nli-matryoshka",
      "bge_instr": "BAAI/bge-base-en-v1.5",
      "bge_chunk": "BAAI/bge-base-en-v1.5"}
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def hf_pool(texts, device, how, layer=None, quant=None, normalize=True):
    """MiniLM through transformers with a chosen pooling / layer / precision."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MINILM)
    m = AutoModel.from_pretrained(MINILM)
    if quant == "int8":
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        device = "cpu"
    m = m.to(device).eval()
    if quant == "fp16":
        m = m.half()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            o = m(**b, output_hidden_states=layer is not None)
            h = (o.hidden_states[layer] if layer is not None else o.last_hidden_state).float()
            mask = b["attention_mask"][..., None].float()
            if how == "cls":
                e = h[:, 0]
            elif how == "max":
                e = (h - 1e4 * (1 - mask)).max(1).values
            else:
                e = (h * mask).sum(1) / mask.sum(1)
            out.append(e.cpu().numpy())
    x = np.concatenate(out)
    return unit(x) if normalize else x


def st_encode(key, texts, device, task):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(ST[key], device=device)
    if device == "cuda":
        m = m.half()                                   # the GPU is shared with llama-server: fp16, small batches
    kw = dict(batch_size=8 if device == "cuda" else 32, normalize_embeddings=True, show_progress_bar=False)
    if key == "e5":
        return m.encode(["query: " + s for s in texts], **kw)
    if key == "bge_instr":
        import mteb
        desc = mteb.get_task(task).metadata.description.strip()
        return m.encode([f"Represent this text for the task: {desc}\n{s}" for s in texts], **kw)
    if key == "bge_chunk":
        tok = m.tokenizer
        out = []
        for s in texts:
            ids = tok(s, add_special_tokens=False)["input_ids"]
            chunks = [tok.decode(ids[i:i + 500]) for i in range(0, max(len(ids), 1), 500)] or [s]
            e = m.encode(chunks, **kw)
            out.append(e.mean(0))
        return unit(np.array(out))
    return m.encode(texts, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--ref", default="", help="subpool under cache/mteb/ holding reference .npz and tasks.txt (e.g. new)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    ref_dir = CACHE / args.ref if args.ref else CACHE
    out_dir = CACHE / args.key
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.tasks:
        names = args.tasks.split(",")
    elif args.ref and (ref_dir / "tasks.txt").exists():
        names = (ref_dir / "tasks.txt").read_text().split()
    else:
        names = sorted(p.stem for p in TEXTS.glob("*.json") if not p.stem.startswith("_"))
    for name in names:
        out = out_dir / f"{name}.npz"
        if out.exists():
            continue
        d = json.load(open(TEXTS / f"{name}.json"))
        ref = np.load(ref_dir / f"{name}.npz")
        texts = d["tr"] + d["te"]
        k = args.key
        if k in ST:
            x = st_encode(k, texts, args.device, name)
        elif k == "minilm_cls":
            x = hf_pool(texts, args.device, "cls")
        elif k == "minilm_max":
            x = hf_pool(texts, args.device, "max")
        elif k == "minilm_l3":
            x = hf_pool(texts, args.device, "mean", layer=3)
        elif k == "minilm_raw":
            x = hf_pool(texts, args.device, "mean", normalize=False)
        elif k == "minilm_int8":
            x = hf_pool(texts, args.device, "mean", quant="int8")
        elif k == "minilm_fp16":
            x = hf_pool(texts, args.device, "mean", quant="fp16")
        else:
            sys.exit(f"unknown key {k}")
        x = np.asarray(x, dtype=np.float32)
        h = len(d["tr"])
        np.savez_compressed(out, xtr=x[:h], ytr=ref["ytr"], xte=x[h:], yte=ref["yte"])
        print(f"{k} {name}: {x.shape}", flush=True)


if __name__ == "__main__":
    main()
