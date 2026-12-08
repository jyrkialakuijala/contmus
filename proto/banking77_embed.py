"""Embed Banking77 with a frozen sentence encoder and cache the vectors.

Data: train.csv / test.csv from PolyAI-LDN/task-specific-datasets
(banking_data), expected in cache/banking77/. Output:
cache/banking77/<model name>.npz with unit-length embeddings and labels.

    python3 banking77_embed.py sentence-transformers/all-MiniLM-L6-v2
"""
import csv
import pathlib
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

DIR = pathlib.Path(__file__).parent / "cache" / "banking77"


def read(name):
    with open(DIR / f"{name}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["category"] for r in rows]


def main():
    model_name = sys.argv[1]
    device = sys.argv[2] if len(sys.argv) > 2 else "cuda"
    xtr, ctr = read("train")
    xte, cte = read("test")
    classes = sorted(set(ctr))
    idx = {c: i for i, c in enumerate(classes)}
    enc = SentenceTransformer(model_name, device=device)
    emb = lambda t: enc.encode(t, batch_size=64, normalize_embeddings=True,
                               convert_to_numpy=True).astype(np.float64)
    out = DIR / (model_name.split("/")[-1] + ".npz")
    np.savez_compressed(out, xtr=emb(xtr), ytr=np.array([idx[c] for c in ctr]),
                        xte=emb(xte), yte=np.array([idx[c] for c in cte]),
                        classes=np.array(classes))
    print(f"{model_name}: train {len(xtr)}, test {len(xte)}, {len(classes)} classes -> {out}")


if __name__ == "__main__":
    main()
