"""Idea 309: a new task pool for an out-of-sample check of the gain predictor (308, fitted and
committed before these tasks were embedded): the next 30 candidates of cache/mteb/candidates.txt
that load (same filters, rng-7 sample, cap 2000), embedded with BGE base and MiniLM into
cache/mteb/new/ and cache/mteb/new_minilm/ (with tasks.txt), for ideas 2610/2611.

    python3 prep_newpool.py [--device cuda]
"""
import argparse
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent
DIR = HERE / "cache" / "mteb"


def main():
    import mteb
    from sentence_transformers import SentenceTransformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    used = set((DIR / "tasks.txt").read_text().split())
    cand = [n for n in (DIR / "candidates.txt").read_text().split() if n not in used]
    encs = {"new": SentenceTransformer("BAAI/bge-base-en-v1.5", device=args.device),
            "new_minilm": SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=args.device)}
    encs["new"].max_seq_length = 512
    for k in encs:
        (DIR / k).mkdir(parents=True, exist_ok=True)
    done = []
    for name in cand:
        if len(done) == 30:
            break
        if all((DIR / k / f"{name}.npz").exists() for k in encs):
            done.append(name)
            continue
        try:
            t = mteb.get_task(name)
            t.load_data()
            ds = t.dataset["default"] if "default" in t.dataset else t.dataset
            texts, labels = [], []
            for split in ds.values():
                if "text" not in split.column_names or "label" not in split.column_names:
                    continue
                texts += list(split["text"]); labels += [str(v) for v in split["label"]]
            keep = [i for i, (s, l) in enumerate(zip(texts, labels)) if s and l]
            perm = np.random.default_rng(7).permutation(keep)[:2000]
            texts = [texts[i] for i in perm]
            _, y = np.unique([labels[i] for i in perm], return_inverse=True)
            if len(texts) < 100 or y.max() < 1:
                continue
            h = len(texts) // 2
            for k, enc in encs.items():
                x = enc.encode(texts, batch_size=16, normalize_embeddings=True).astype(np.float64)
                np.savez_compressed(DIR / k / f"{name}.npz", xtr=x[:h], ytr=y[:h], xte=x[h:], yte=y[h:])
            done.append(name)
            print(name, len(texts), y.max() + 1, flush=True)
        except Exception as e:
            print(name, "failed", e, flush=True)
    for k in encs:
        (DIR / k / "tasks.txt").write_text("\n".join(sorted(done)) + "\n")


if __name__ == "__main__":
    main()
