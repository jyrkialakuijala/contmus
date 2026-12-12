"""Recover the texts behind cache/mteb/<task>.npz: the same loading, filtering and
permutation as mteb_sweep.embed (rng 7, CAP 2000), saved as cache/mteb_texts/<task>.json
({"tr": [...], "te": [...]} in the npz's row order). Checked by re-embedding a few texts
with MiniLM on the CPU and comparing to the cached MiniLM vectors.

    HF_DATASETS_OFFLINE=1 python3 mteb_texts.py
"""
import json
import pathlib

import numpy as np

DIR = pathlib.Path(__file__).parent / "cache" / "mteb"
OUT = pathlib.Path(__file__).parent / "cache" / "mteb_texts"
CAP = 2000


def texts_of(name):
    import mteb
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
    perm = np.random.default_rng(7).permutation(keep)[:CAP]
    texts = [texts[i] for i in perm]
    names, y = np.unique([labels[i] for i in perm], return_inverse=True)
    return texts, y, list(names)


def main():
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (DIR / "tasks.txt").read_text().split():
        out = OUT / f"{name}.json"
        if out.exists():
            continue
        try:
            texts, y, label_names = texts_of(name)
        except Exception as e:
            print(f"{name}: failed ({type(e).__name__}: {e})", flush=True)
            continue
        d = np.load(DIR / f"{name}.npz")
        h = len(texts) // 2
        ok_y = (y[:h] == d["ytr"]).all() and (y[h:] == d["yte"]).all() and len(d["ytr"]) == h
        dm = np.load(DIR / "minilm" / f"{name}.npz")
        x = enc.encode(texts[:3] + texts[h:h + 3], normalize_embeddings=True)
        ref = np.concatenate([dm["xtr"][:3], dm["xte"][:3]])
        cos = float((x * ref).sum(1).min())
        json.dump({"tr": texts[:h], "te": texts[h:], "label_names": label_names,
                   "labels_match": bool(ok_y), "min_cos": cos}, open(out, "w"))
        print(f"{name}: {len(texts)} texts, labels match {ok_y}, min cos {cos:.4f}", flush=True)


if __name__ == "__main__":
    main()
