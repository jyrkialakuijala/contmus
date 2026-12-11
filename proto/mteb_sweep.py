"""Select and embed 100 English single-label classification datasets from MTEB
(the benchmark that also carries Banking77), for a sweep with sslr.py.

Every labeled split of a task is pooled (many LegalBench tasks have a train
split of a few examples only), shuffled with a fixed seed, capped at 2000
samples and halved: at most 1000 for training (sslr.py holds a quarter of
that out for validation) and at most 1000 for testing. Texts are embedded
with BAAI/bge-base-en-v1.5 (unit length, 512 tokens at most) into
cache/mteb/<task>.npz with xtr, ytr, xte, yte.

    python3 mteb_sweep.py select        # writes cache/mteb/candidates.txt (in order)
    python3 mteb_sweep.py embed         # embeds the first 100 that load; cache/mteb/tasks.txt
    python3 mteb_sweep.py embed sentence-transformers/all-MiniLM-L6-v2 minilm
                                        # the same tasks and texts, another encoder:
                                        # cache/mteb/minilm/<task>.npz (sslr.py mteb minilm/<task>)
"""
import os
import pathlib
import sys

import numpy as np

DIR = pathlib.Path(__file__).parent / "cache" / "mteb"
EXCLUDE = ("Banking77",                 # done separately
           "SciRepEval",                # different format
           "LanguageClassification", "SouthAfricanLang")   # language identification
N_TASKS, CAP = 100, 2000


def select():
    import mteb
    tasks = [t for t in mteb.get_tasks(task_types=["Classification"])
             if not isinstance(t.metadata.eval_langs, dict)
             and list(t.metadata.languages) == ["eng"]
             and not any(t.metadata.name.startswith(e) for e in EXCLUDE)]
    names = sorted(t.metadata.name for t in tasks)
    # one version per task: drop "X" when "X.v2" is also there
    names = [n for n in names if not (n + ".v2") in names]
    legal = [n for n in names if "LegalBench" in n]
    other = [n for n in names if "LegalBench" not in n]
    rng = np.random.default_rng(2026)
    order = other + list(rng.permutation(legal))   # embed() takes the first 100 that load
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "candidates.txt").write_text("\n".join(order) + "\n")
    print(f"{len(other)} non-legal and {len(legal)} LegalBench candidates")


def embed(model="BAAI/bge-base-en-v1.5", sub=""):
    import mteb
    from sentence_transformers import SentenceTransformer
    dev = os.environ.get("EMBED_DEVICE", "cuda")
    enc = SentenceTransformer(model, device=dev)
    enc.max_seq_length = min(512, enc.max_seq_length or 512)
    names = ((DIR / "tasks.txt").read_text() if sub else (DIR / "candidates.txt").read_text()).split()
    (DIR / sub).mkdir(parents=True, exist_ok=True)
    done = []
    for name in names:
        if len(done) == N_TASKS:
            break
        out = DIR / sub / f"{name}.npz"
        if out.exists():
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
                texts += list(split["text"])
                labels += [str(v) for v in split["label"]]
            keep = [i for i, (s, l) in enumerate(zip(texts, labels)) if s and l]
            perm = np.random.default_rng(7).permutation(keep)[:CAP]
            texts = [texts[i] for i in perm]
            _, y = np.unique([labels[i] for i in perm], return_inverse=True)
            if len(texts) < 100 or y.max() < 1:
                print(f"{name}: skipped ({len(texts)} samples, {y.max() + 1} classes)", flush=True)
                continue
            x = enc.encode(texts, batch_size=8 if sub else 32,   # small: the GPU is shared
                           normalize_embeddings=True,
                           convert_to_numpy=True).astype(np.float64)
            h = len(x) // 2
            np.savez_compressed(out, xtr=x[:h], ytr=y[:h], xte=x[h:], yte=y[h:])
            done.append(name)
            print(f"{name}: {len(x)} samples, {y.max() + 1} classes", flush=True)
        except Exception as e:            # a task that will not load is reported and skipped
            print(f"{name}: failed ({type(e).__name__}: {e})", flush=True)
    if not sub:
        (DIR / "tasks.txt").write_text("\n".join(sorted(done)) + "\n")
    print(f"{len(done)} tasks in tasks.txt")


if __name__ == "__main__":
    {"select": select, "embed": embed}[sys.argv[1]](*sys.argv[2:])
