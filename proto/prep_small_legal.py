"""Build the small legal transfer pool from local Hugging Face Arrow datasets."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa

from prep_nonlegal import DIR, TEXTS, ENC, norm

POOL = DIR / "small_legal"


def key(name):
    return re.sub("[^a-z0-9]", "", name.lower().split("legal_bench")[0].split("legalbench")[0])


def prepare(root):
    used = set()
    seen = set()
    for pool in (DIR, DIR / "new", DIR / "nl_bge"):
        used.update((pool / "tasks.txt").read_text().split())
    used.update(p.stem for p in TEXTS.glob("ML*.json"))
    for name in sorted(used):
        data = json.loads((TEXTS / f"{name}.json").read_text())
        seen.update(norm(s) for s in data["tr"] + data["te"])
    sources = {key(p.name.split("___", 1)[1]): p for p in root.glob("mteb___*legal_bench*") if p.is_dir()}
    tasks = {}
    for name in sorted(set((DIR / "candidates.txt").read_text().split()) - used):
        if key(name) not in sources:
            continue
        files = sorted(sources[key(name)].rglob("*.arrow"))
        if not files:
            continue
        if len({p.parent for p in files}) != 1:
            raise ValueError(f"Multiple dataset versions for {name}")
        rows = {}
        for path in files:
            with pa.ipc.open_stream(str(path)) as reader:
                for row in reader.read_all().to_pylist():
                    text = row["text"]
                    k = norm(text or "")
                    if k and k not in seen and row["label"] is not None:
                        rows.setdefault(k, (text, str(row["label"])))
        labels, y, counts = np.unique([v[1] for v in rows.values()], return_inverse=True, return_counts=True)
        print(name, len(rows), counts, flush=True)
        if not (40 <= len(rows) < 100 and len(labels) >= 2 and min(counts) >= 8):
            continue
        seen.update(rows)
        order = np.random.default_rng(7).permutation(len(rows))
        texts = [v[0] for v in rows.values()]
        tasks["Small_" + name] = ([texts[i] for i in order], y[order])
    if not tasks:
        raise ValueError("No eligible cached tasks")
    return tasks


def encode(tasks, device):
    from sentence_transformers import SentenceTransformer
    POOL.mkdir(exist_ok=True)
    for name, (texts, y) in tasks.items():
        h = len(y) // 2
        data = dict(tr=texts[:h], te=texts[h:], labels=y.tolist())
        p = TEXTS / f"{name}.json"
        if p.exists() and json.loads(p.read_text()) != data:
            raise ValueError(f"Changed rows for {name}, use a separate cache")
        p.write_text(json.dumps(data))
    for enc in ("bge", "e5", "mpnet"):
        out = POOL if enc == "bge" else DIR / enc
        out.mkdir(exist_ok=True)
        todo = [n for n in tasks if not (out / f"{n}.npz").exists()]
        if not todo:
            continue
        model = SentenceTransformer(ENC[enc], device=device)
        for name in todo:
            texts, y = tasks[name]
            h = len(y) // 2
            if enc == "e5":
                texts = ["query: " + t for t in texts]
            x = model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
            tmp = out / f"{name}.tmp.npz"
            np.savez_compressed(tmp, xtr=x[:h], xte=x[h:], ytr=y[:h], yte=y[h:])
            tmp.replace(out / f"{name}.npz")
            print(enc, name, len(x), flush=True)
        del model
    (POOL / "tasks.txt").write_text("".join(n + "\n" for n in tasks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / ".cache/huggingface/datasets")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    encode(prepare(args.root), args.device)
