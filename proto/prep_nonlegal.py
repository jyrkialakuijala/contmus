"""Held-out pool of non-legal English tasks: none is a development task (cache/mteb/tasks.txt) or
one of the 30 legal held-out tasks (prep_newpool.py).

    python3 prep_nonlegal.py texts            # download, filter, split → cache/mteb_texts/NL_<task>.json
    python3 prep_nonlegal.py embed bge minilm mpnet e5 gte [--threads 8]

Same sampling as prep_newpool.py (rng 7, at most 2000 rows, halves for training and test), plus:
classes with fewer than 10 sampled rows are dropped (long-tailed intents), and a task is dropped
if more than 2 % of its texts occur in the development tasks or in a task taken before it.
Embeddings: cache/mteb/nl_<encoder>/NL_<task>.npz, with the task list in tasks.txt."""
import argparse
import json
import pathlib
import re

import numpy as np

HERE = pathlib.Path(__file__).parent
DIR, TEXTS = HERE / "cache" / "mteb", HERE / "cache" / "mteb_texts"
CAP, MIN_CLASS = 2000, 10
MTEB = ["AmazonCounterfactualClassification", "AmazonReviewsClassification", "Banking77Classification.v2",
        "HUMEMultilingualSentimentClassification", "MTOPDomainClassification", "MTOPIntentClassification",
        "MasakhaNEWSClassification", "MassiveIntentClassification", "MassiveScenarioClassification",
        "MultiHateClassification", "MultilingualSentimentClassification", "NusaX-senti",
        "RuNLUIntentClassification", "RuSciBenchCoreRiscClassification", "RuSciBenchGRNTIClassification.v2",
        "RuSciBenchOECDClassification.v2", "RuSciBenchPubTypeClassification", "SIB200Classification.v3",
        "ScandiSentClassification", "SciRepEvalBiomimicryClassification", "SciRepEvalDRSMClassification",
        "SciRepEvalMeSHDescriptorsClassification", "TweetSentimentClassification"]
HF = {"TRECQuestionType": "SetFit/TREC-QC", "Subjectivity": "SetFit/subj", "CustomerReviews": "SetFit/CR",
      "EnronSpam": "SetFit/enron_spam", "Newsgroups20": "SetFit/20_newsgroups", "SMSSpam": "ucirvine/sms_spam",
      "StanfordSentiment5": "SetFit/sst5", "EthosHate": "SetFit/ethos_binary"}
ENC = {"bge": "BAAI/bge-base-en-v1.5", "minilm": "sentence-transformers/all-MiniLM-L6-v2",
       "mpnet": "sentence-transformers/all-mpnet-base-v2", "e5": "intfloat/e5-small-v2", "gte": "thenlper/gte-small"}


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def rows_mteb(name):
    import mteb
    t = mteb.get_task(name, languages=["eng"])
    t.load_data()
    ds = t.dataset
    if isinstance(next(iter(ds.values())), dict):                     # {subset: {split: rows}}
        keys = [k for k in t.hf_subsets if k in ds]
        assert len(keys) >= 1, f"no English subset in {list(ds)[:5]}"
        ds = ds[keys[0]]
    texts, labels = [], []
    for split in ds.values():
        if "text" in split.column_names and "label" in split.column_names:
            texts += list(split["text"])
            labels += [str(v) for v in split["label"]]
    assert texts, f"no text/label columns in {[sp.column_names for sp in ds.values()]}"
    return texts, labels


def rows_hf(repo):
    import datasets
    texts, labels = [], []
    for split in datasets.load_dataset(repo).values():
        c = split.column_names
        col = "text" if "text" in c else "sms"
        lab = "label_coarse" if "label_coarse" in c else "label"
        texts += list(split[col])
        labels += [str(v) for v in split[lab]]
    return texts, labels


def make_texts():
    seen = set()
    for p in TEXTS.glob("*.json"):
        if not p.name.startswith(("_", "NL_", "ML")):
            d = json.load(open(p))
            seen |= {norm(s) for s in d["tr"] + d["te"]}
    print(f"{len(seen)} development texts", flush=True)
    done = []
    for name, get in [(n, lambda n=n: rows_mteb(n)) for n in MTEB] + [(n, lambda r=r: rows_hf(r)) for n, r in HF.items()]:
        try:
            texts, labels = get()
        except Exception as e:
            print(f"{name}: FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
            continue
        first, keep = set(), []                                        # first copy of every text
        for i, (s, l) in enumerate(zip(texts, labels)):
            if isinstance(s, str) and s.strip() and l not in ("", "-1") and norm(s) not in first:
                first.add(norm(s))
                keep.append(i)
        keep = np.random.default_rng(7).permutation(keep)[:CAP]
        names, y, n = np.unique([labels[i] for i in keep], return_inverse=True, return_counts=True)
        keep = keep[n[y] >= MIN_CLASS]
        names, y = np.unique([labels[i] for i in keep], return_inverse=True)
        T = [texts[i] for i in keep]
        dup = np.mean([norm(s) in seen for s in T]) if T else 1.0
        ok = len(T) >= 100 and len(names) >= 2 and dup <= 0.02
        print(f"{name}: {len(texts)} rows → {len(T)}, K={len(names)}, {np.median([len(s.split()) for s in T] or [0]):.0f} "
              f"words, {100 * dup:.1f} % seen before{'' if ok else '  → DROPPED'}", flush=True)
        if not ok:
            continue
        seen |= {norm(s) for s in T}
        h = len(T) // 2
        key = "NL_" + name
        json.dump({"tr": T[:h], "te": T[h:], "ytr": y[:h].tolist(), "yte": y[h:].tolist(),
                   "label_names": names.tolist()}, open(TEXTS / f"{key}.json", "w"))
        done.append(key)
    (DIR / "nl_tasks.txt").write_text("\n".join(sorted(done)) + "\n")
    print(len(done), "tasks")


def embed(keys, threads):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(threads)
    tasks = (DIR / "nl_tasks.txt").read_text().split()
    for k in keys:
        out = DIR / f"nl_{k}"
        out.mkdir(parents=True, exist_ok=True)
        m = SentenceTransformer(ENC[k], device="cpu")
        if k == "bge":
            m.max_seq_length = 512
        for i, n in enumerate(tasks):
            if not (out / f"{n}.npz").exists():
                d = json.load(open(TEXTS / f"{n}.json"))
                T = d["tr"] + d["te"]
                T = ["query: " + s for s in T] if k == "e5" else T     # as embed_more.py
                x = m.encode(T, batch_size=16, normalize_embeddings=True).astype(np.float64)
                h = len(d["tr"])
                np.savez_compressed(out / f"{n}.npz", xtr=x[:h], ytr=np.array(d["ytr"]), xte=x[h:], yte=np.array(d["yte"]))
            print(f"{k} {i + 1}/{len(tasks)} {n}", flush=True)
        (out / "tasks.txt").write_text("\n".join(tasks) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["texts", "embed"])
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    make_texts() if a.what == "texts" else embed(a.keys, a.threads)
