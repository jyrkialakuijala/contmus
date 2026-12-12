"""New domains in the MTEB cache format (cache/mteb/<domain>/<task>.npz: xtr, ytr, xte, yte,
unit rows; up to 2000 samples halved at random with rng 7, as mteb_sweep), plus
cache/mteb/<domain>/tasks.txt, so the harness runs ideas 2610 / 2611 on them unchanged.

    python3 prep_domains.py tab|img|audio|massive|xling|pair [--device cuda]

  tab      214  OpenML tabular datasets: standardized numeric + one-hot categorical
  img      212  DINOv2-small CLS embeddings of CIFAR-10, CIFAR-100 (20 coarse), Fashion-MNIST, beans
  audio    213  CLAP (laion/clap-htsat-unfused) audio embeddings of ESC-50 (5 s clips)
  massive  206  MASSIVE intents in 5 languages, multilingual MiniLM
  xling    279  MASSIVE: stored and validation in English, test in another language
  pair     210  MTEB pair classification: [u ⊙ v, |u − v|] of MiniLM embeddings
"""
import argparse
import pathlib

import numpy as np
import torch

HERE = pathlib.Path(__file__).parent
CACHE = HERE / "cache" / "mteb"
CAP = 2000


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def save(dom, name, x, y, xte=None, yte=None):
    """Halve (x, y) at random (rng 7, cap 2000), or use the given test part."""
    out = CACHE / dom
    out.mkdir(parents=True, exist_ok=True)
    _, y = np.unique(np.asarray(y), return_inverse=True) if yte is None else (None, np.asarray(y))
    if xte is None:
        p = np.random.default_rng(7).permutation(len(y))[:CAP]
        h = len(p) // 2
        xtr, ytr, xte, yte = x[p[:h]], y[p[:h]], x[p[h:]], y[p[h:]]
    else:
        xtr, ytr = x, y
    np.savez_compressed(out / f"{name}.npz", xtr=unit(xtr), ytr=ytr, xte=unit(xte), yte=np.asarray(yte))
    names = set((out / "tasks.txt").read_text().split()) if (out / "tasks.txt").exists() else set()
    (out / "tasks.txt").write_text("\n".join(sorted(names | {name})) + "\n")
    print(dom, name, xtr.shape, len(xte), "classes", len(np.unique(ytr)), flush=True)


def sample(n, k=CAP, seed=7):
    return np.random.default_rng(seed).permutation(n)[:k]


# ---------------------------------------------------------------- 214

TAB = ["adult", "credit-g", "diabetes", "phoneme", "spambase", "segment", "vehicle", "satimage",
       "letter", "mfeat-factors", "kc1", "blood-transfusion-service-center",
       "banknote-authentication", "wdbc", "ozone-level-8hr", "steel-plates-fault", "car",
       "wine-quality-red", "cmc", "vowel"]


def tab(args):
    import pandas as pd
    from sklearn.datasets import fetch_openml
    for name in TAB:
        if (CACHE / "tab" / f"{name}.npz").exists():
            continue
        try:
            d = fetch_openml(name, version=1, as_frame=True, parser="auto")
        except Exception:
            try:                                   # sklearn's pandas ARFF parser fails on int categories
                d = fetch_openml(name, version=1, as_frame=True, parser="liac-arff")
            except Exception as e:
                print("tab", name, "failed", e)
                continue
        X, y = d.data, d.target.astype(str)
        idx = sample(len(y))
        X, y = X.iloc[idx], y.iloc[idx].to_numpy()
        num = X.select_dtypes("number")
        cat = X.drop(columns=num.columns)
        parts = []
        if num.shape[1]:
            v = num.to_numpy(dtype=float)
            v = np.where(np.isnan(v), np.nanmean(v, 0), v)
            parts.append((v - v.mean(0)) / (v.std(0) + 1e-9))
        if cat.shape[1]:
            parts.append(pd.get_dummies(cat.astype(str)).to_numpy(dtype=float))
        x = np.concatenate(parts, 1)
        save("tab", name, x, y)


# ---------------------------------------------------------------- 212

IMG = [("cifar10", "uoft-cs/cifar10", "img", "label"),
       ("cifar100_coarse", "uoft-cs/cifar100", "img", "coarse_label"),
       ("fashion_mnist", "zalando-datasets/fashion_mnist", "image", "label"),
       ("beans", "AI-Lab-Makerere/beans", "image", "labels")]


def img(args):
    from datasets import load_dataset
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    m = AutoModel.from_pretrained("facebook/dinov2-small").to(args.device).eval()
    for name, repo, col, lab in IMG:
        if (CACHE / "img" / f"{name}.npz").exists():
            continue
        ds = load_dataset(repo, split="train")
        idx = sample(len(ds))
        ds = ds.select(idx)
        out = []
        with torch.no_grad():
            for i in range(0, len(ds), 64):
                ims = [im.convert("RGB") for im in ds[i:i + 64][col]]
                b = proc(images=ims, return_tensors="pt").to(args.device)
                out.append(m(**b).pooler_output.float().cpu().numpy())
        y = np.asarray(ds[lab])
        x = np.concatenate(out)
        save("img", name, x, y)


# ---------------------------------------------------------------- 213

def audio(args):
    from datasets import Audio, load_dataset
    from transformers import ClapModel, ClapProcessor
    if (CACHE / "audio" / "esc50.npz").exists():
        return
    ds = load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(sampling_rate=48_000))
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    m = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(args.device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ds), 16):
            a = [r["array"] for r in ds[i:i + 16]["audio"]]
            b = proc(audios=a, sampling_rate=48_000, return_tensors="pt").to(args.device)
            out.append(m.get_audio_features(**b).float().cpu().numpy())
    save("audio", "esc50", np.concatenate(out), np.asarray(ds["target"]))


# ---------------------------------------------------------------- 206 / 279

LANGS = ["en", "de", "fi", "ja", "sw"]
ML = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def massive_rows(lang):
    from datasets import load_dataset
    ds = load_dataset("mteb/amazon_massive_intent", lang, split="train")
    return list(ds["text"]), list(ds["label"]), list(ds["id"]) if "id" in ds.column_names else None


def massive(args):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(ML, device=args.device)
    for lang in LANGS:
        if (CACHE / "massive" / f"{lang}.npz").exists():
            continue
        tx, y, _ = massive_rows(lang)
        idx = sample(len(y))
        x = enc.encode([tx[i] for i in idx], normalize_embeddings=True, batch_size=64)
        save("massive", lang, x, [y[i] for i in idx])


def xling(args):
    """Stored and validation: 1000 English utterances. Test: 1000 other utterances in language L
    (labels mapped through the English label set)."""
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(ML, device=args.device)
    te, ye, _ = massive_rows("en")
    p = np.random.default_rng(7).permutation(len(ye))
    tr_idx = p[:1000]
    labels = sorted(set(map(str, ye)))
    code = {l: i for i, l in enumerate(labels)}
    xtr = enc.encode([te[i] for i in tr_idx], normalize_embeddings=True, batch_size=64)
    ytr = np.array([code[str(ye[i])] for i in tr_idx])
    for lang in LANGS[1:]:
        if (CACHE / "xling" / f"en_to_{lang}.npz").exists():
            continue
        tl, yl, _ = massive_rows(lang)
        q = np.random.default_rng(8).permutation(len(yl))
        q = [i for i in q if i not in set(tr_idx)][:1000]          # rows are parallel across locales
        xte = enc.encode([tl[i] for i in q], normalize_embeddings=True, batch_size=64)
        yte = np.array([code.get(str(yl[i]), -1) for i in q])
        save("xling", f"en_to_{lang}", xtr, ytr, xte[yte >= 0], yte[yte >= 0])
        save("xling", f"{lang}_to_{lang}",
             enc.encode([tl[i] for i in tr_idx], normalize_embeddings=True, batch_size=64), ytr,
             xte[yte >= 0], yte[yte >= 0])


# ---------------------------------------------------------------- 210

PAIRS = [("twittersemeval2015", "mteb/twittersemeval2015-pairclassification"),
         ("sprintduplicates", "mteb/sprintduplicatequestions-pairclassification"),
         ("twitterurl", "mteb/twitterurlcorpus-pairclassification")]


def pair(args):
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=args.device)
    for name, repo in PAIRS:
        if (CACHE / "pair" / f"{name}.npz").exists():
            continue
        ds = load_dataset(repo, split="test")
        r = ds[0]
        k1, k2 = ("sentence1", "sentence2") if "sentence1" in r else ("sent1", "sent2")
        if isinstance(r[k1], list):                    # one row holding all pairs
            s1, s2, y = r[k1], r[k2], r["labels"]
        else:
            s1, s2, y = ds[k1], ds[k2], ds["labels"]
        idx = sample(len(y))
        u = enc.encode([s1[i] for i in idx], normalize_embeddings=True, batch_size=64)
        v = enc.encode([s2[i] for i in idx], normalize_embeddings=True, batch_size=64)
        x = np.concatenate([u * v, np.abs(u - v)], 1)
        save("pair", name, x, [y[i] for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tab", "img", "audio", "massive", "xling", "pair"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    globals()[args.what](args)


if __name__ == "__main__":
    main()
