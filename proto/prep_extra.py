"""Idea 202: rows beyond the 2000-row sample of each MTEB task (the same rng-7 permutation,
positions 2000 … 8000), embedded with MiniLM, labels mapped to the cached label order
(rows of labels outside it dropped): cache/mteb_extra/minilm/<task>.npz (x, y).

    HF_DATASETS_OFFLINE=1 python3 prep_extra.py [--device cuda]
"""
import argparse
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE / "cache" / "mteb_extra" / "minilm"
EXTRA = 6000


def main():
    import mteb
    from sentence_transformers import SentenceTransformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=args.device)
    for f in sorted((HERE / "cache" / "mteb_texts").glob("*.json")):
        name = f.stem
        if name.startswith("_") or (OUT / f"{name}.npz").exists():
            continue
        names = json.load(open(f))["label_names"]
        t = mteb.get_task(name)
        t.load_data()
        ds = t.dataset["default"] if "default" in t.dataset else t.dataset
        texts, labels = [], []
        for split in ds.values():
            if "text" not in split.column_names or "label" not in split.column_names:
                continue
            texts += list(split["text"])
            labels += [str(v) for v in split["label"]]
        keep = [i for i, (s, l) in enumerate(zip(texts, labels)) if s and l]
        perm = np.random.default_rng(7).permutation(keep)[2000:2000 + EXTRA]
        code = {str(n): k for k, n in enumerate(names)}
        rows = [i for i in perm if labels[i] in code]
        if len(rows) < 100:
            print(name, "no extra rows", flush=True)
            np.savez_compressed(OUT / f"{name}.npz", x=np.zeros((0, 384), np.float32), y=np.zeros(0, int))
            continue
        x = enc.encode([texts[i] for i in rows], normalize_embeddings=True, batch_size=64)
        y = np.array([code[labels[i]] for i in rows])
        np.savez_compressed(OUT / f"{name}.npz", x=x.astype(np.float32), y=y)
        print(name, x.shape, flush=True)


if __name__ == "__main__":
    main()
