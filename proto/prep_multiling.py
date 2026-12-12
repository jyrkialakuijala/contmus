"""Multilingual benchmark for ideas 401–418 (research/improvements.md §21).

Tasks (named ML<dataset>_<lang>):
  parallel  MASSIVE intent and scenario, SIB200 topics, in en de fi zh ja sw ar ru. The same
            sampled utterances in every language (MASSIVE by id, SIB200 by row), so a row index
            means the same sentence in all 8 languages, and sslr.splits (which depends only on
            the row count and split number) puts translations in the same half: a test
            sentence's translations are never in any language's stored set.
  native    German news topics (10kGNAD) and political sentiment, Finnish toxicity and
            ScandiSent, Chinese TNews, IFlyTek, JDReview, Waimai and OnlineShopping.
  multi     Amazon reviews (de en zh ja), MTOP intent (de en), multilingual sentiment (de fi zh).
Each: pooled splits, rng-7 sample of at most 2000 rows, halves as in mteb_sweep.py.

Encoders (cache/mteb/<key>/<task>.npz, tasks.txt):
  ml_bgem3    BAAI/bge-m3 dense; also its sparse lexical weights (cache/mteb_tok/ml_bgem3_sparse,
              top 256 per text) and ColBERT vectors (cache/mteb_tok/ml_bgem3_colbert, 32 per
              text, fp16, cyclic padding) for 409 / 410
  ml_me5l     intfloat/multilingual-e5-large ("query: " prefix)
  ml_me5b     intfloat/multilingual-e5-base
  ml_labse    sentence-transformers/LaBSE
  ml_mmpnet   paraphrase-multilingual-mpnet-base-v2
  ml_mminilm  paraphrase-multilingual-MiniLM-L12-v2
  ml_bgeen    BAAI/bge-base-en-v1.5, the English-only model, as the mismatched control (416)
Texts: cache/mteb_texts/<task>.json (tr, te, label_names, lang, parallel).

    python3 prep_multiling.py data            # texts only (CPU, downloads)
    python3 prep_multiling.py embed [keys…]   # embeddings (GPU); skips files that exist
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
TEXTS = HERE / "cache" / "mteb_texts"
MTEB = HERE / "cache" / "mteb"
TOK = HERE / "cache" / "mteb_tok"
CAP = 2000
LANGS = ["en", "de", "fi", "zh", "ja", "sw", "ar", "ru"]
MASSIVE_SUB = {"en": "en", "de": "de", "fi": "fi", "zh": "zh-CN", "ja": "ja", "sw": "sw", "ar": "ar", "ru": "ru"}
SIB_SUB = {"en": "eng_Latn", "de": "deu_Latn", "fi": "fin_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
           "sw": "swh_Latn", "ar": "arb_Arab", "ru": "rus_Cyrl"}
ISO3 = {"eng": "en", "deu": "de", "fin": "fi", "zho": "zh", "cmn": "zh", "jpn": "ja", "swa": "sw",
        "swh": "sw", "ara": "ar", "arb": "ar", "rus": "ru"}
NATIVE = ["TenKGnadClassification.v2", "GermanPoliticiansTwitterSentimentClassification.v2",
          "FinToxicityClassification.v2", "ScandiSentClassification", "TNews.v2", "IFlyTek.v2",
          "JDReview.v2", "Waimai.v2", "OnlineShopping"]
MULTI = {"AmazonReviewsClassification": ["de", "en", "zh", "ja"], "MTOPIntentClassification": ["de", "en"],
         "MultilingualSentimentClassification": ["de", "fi", "zh"]}
ENC = {"ml_bgem3": ("BAAI/bge-m3", ""), "ml_mminilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
       "ml_bgeen": ("BAAI/bge-base-en-v1.5", ""), "ml_me5l": ("intfloat/multilingual-e5-large", "query: "),
       "ml_labse": ("sentence-transformers/LaBSE", ""),
       "ml_mmpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", ""),
       "ml_me5b": ("intfloat/multilingual-e5-base", "query: ")}


def clean(name):
    return "ML" + name.replace("Classification", "").replace(".v2", "").replace(".v3", "")


def write(name, lang, texts, labels, parallel):
    _, y = np.unique(labels, return_inverse=True)
    if len(texts) < 100 or y.max() < 1:
        print(name, "skipped", len(texts), flush=True)
        return None
    h = len(texts) // 2
    TEXTS.mkdir(parents=True, exist_ok=True)
    json.dump({"tr": texts[:h], "te": texts[h:], "label_names": sorted(set(labels)), "y": y.tolist(),
               "lang": lang, "parallel": parallel}, open(TEXTS / f"{name}.json", "w"), ensure_ascii=False)
    print(name, len(texts), y.max() + 1, flush=True)
    return name


def subsets(t):
    ds = t.dataset
    if "default" in ds:
        return {"default": ds["default"]}
    if any(k in ds for k in ("train", "test", "validation")):
        return {"default": ds}
    return ds


def pooled(split_dict):
    tx, lb, ids = [], [], []
    for sp in ("train", "validation", "test"):
        if sp not in split_dict:
            continue
        d = split_dict[sp]
        if "text" not in d.column_names or "label" not in d.column_names:
            return None
        tx += list(d["text"]); lb += [str(v) for v in d["label"]]
        ids += list(d["id"]) if "id" in d.column_names else [None] * len(d)
    return tx, lb, ids


def data():
    import mteb
    done = []
    # parallel: MASSIVE by id
    for ds_name in ("MassiveIntentClassification", "MassiveScenarioClassification"):
        t = mteb.get_task(ds_name)
        t.load_data()
        rows = {}
        for lang in LANGS:
            tx, lb, ids = pooled(t.dataset[MASSIVE_SUB[lang]])
            rows[lang] = {i: (s, l) for s, l, i in zip(tx, lb, ids)}
        common = sorted(set.intersection(*(set(r) for r in rows.values())), key=lambda s: int(s))
        common = [i for i in common if all(rows[l][i][0] for l in LANGS)]
        pick = [common[k] for k in np.random.default_rng(7).permutation(len(common))[:CAP]]
        for lang in LANGS:
            done.append(write(f"{clean(ds_name)}_{lang}", lang, [rows[lang][i][0] for i in pick],
                              [rows["en"][i][1] for i in pick], True))
    # parallel: SIB200 by row position
    t = mteb.get_task("SIB200Classification.v3")
    t.load_data()
    P = {lang: pooled(t.dataset[SIB_SUB[lang]]) for lang in LANGS}
    n = min(len(P[l][0]) for l in LANGS)
    perm = np.random.default_rng(7).permutation(n)[:CAP]
    for lang in LANGS:
        done.append(write(f"MLSIB200_{lang}", lang, [P[lang][0][i] for i in perm], [P["en"][1][i] for i in perm], True))
    # native and multi
    jobs = [(n, None) for n in NATIVE] + [(n, l) for n, ls in MULTI.items() for l in ls]
    for name, want in jobs:
        try:
            t = mteb.get_task(name)
            t.load_data()
            for sub, sd in subsets(t).items():
                code = sub.split("_")[0].split("-")[0].lower()
                lang = ISO3.get(code, code)
                if want and lang != want:
                    continue
                if not want:
                    langs = sorted(set(t.metadata.languages))
                    lang = ISO3.get(langs[0], langs[0]) if len(langs) == 1 else lang
                    if lang not in LANGS:
                        continue
                p = pooled(sd)
                if p is None:
                    print(name, sub, "no text/label columns", flush=True)
                    continue
                tx, lb, _ = p
                keep = [i for i, (s, l) in enumerate(zip(tx, lb)) if s and l]
                perm = np.random.default_rng(7).permutation(keep)[:CAP]
                done.append(write(f"{clean(name)}_{lang}", lang, [tx[i] for i in perm], [lb[i] for i in perm], False))
        except Exception as e:
            print(name, "failed", type(e).__name__, e, flush=True)
    done = sorted(d for d in done if d)
    (TEXTS / "ml_tasks.txt").write_text("\n".join(done) + "\n")
    print(len(done), "tasks")


def save(key, name, x, y):
    h = len(y) // 2
    (MTEB / key).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MTEB / key / f"{name}.npz", xtr=x[:h].astype(np.float64), ytr=y[:h],
                        xte=x[h:].astype(np.float64), yte=y[h:])


def embed(keys):
    import torch
    names = (TEXTS / "ml_tasks.txt").read_text().split()
    for key in keys:
        model, prefix = ENC[key]
        todo = [n for n in names if not (MTEB / key / f"{n}.npz").exists()]
        if key == "ml_bgem3":
            todo = [n for n in names if not all(p.exists() for p in (
                MTEB / key / f"{n}.npz", TOK / "ml_bgem3_sparse" / f"{n}.npz", TOK / "ml_bgem3_colbert" / f"{n}.npz"))]
        if not todo:
            continue
        if key == "ml_bgem3":
            from FlagEmbedding import BGEM3FlagModel
            m = BGEM3FlagModel(model, use_fp16=True, devices=["cuda:0"])
        else:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(model, device="cuda").half()
            m.max_seq_length = 512
        for n in todo:
            d = json.load(open(TEXTS / f"{n}.json"))
            tx, y = [prefix + s for s in d["tr"] + d["te"]], np.array(d["y"])
            if key == "ml_bgem3":
                o = m.encode(tx, batch_size=16, max_length=512, return_dense=True, return_sparse=True,
                             return_colbert_vecs=True)
                save(key, n, np.asarray(o["dense_vecs"], np.float64), y)
                idx = np.zeros((len(tx), 256), np.int32); val = np.zeros((len(tx), 256), np.float16)
                for i, lw in enumerate(o["lexical_weights"]):
                    top = sorted(lw.items(), key=lambda kv: -kv[1])[:256]
                    idx[i, :len(top)] = [int(k) for k, _ in top]; val[i, :len(top)] = [v for _, v in top]
                (TOK / "ml_bgem3_sparse").mkdir(parents=True, exist_ok=True)
                np.savez_compressed(TOK / "ml_bgem3_sparse" / f"{n}.npz", idx=idx, val=val)
                cv = np.zeros((len(tx), 32, 1024), np.float16)
                for i, v in enumerate(o["colbert_vecs"]):
                    v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)
                    cv[i] = v[np.arange(32) % len(v)] if len(v) else 0
                (TOK / "ml_bgem3_colbert").mkdir(parents=True, exist_ok=True)
                np.savez(TOK / "ml_bgem3_colbert" / f"{n}.npz", x=cv)
            else:
                x = m.encode(tx, batch_size=16, normalize_embeddings=True).astype(np.float64)
                save(key, n, x, y)
            print(key, n, flush=True)
        del m
        torch.cuda.empty_cache()
        done = sorted(n for n in names if (MTEB / key / f"{n}.npz").exists())
        (MTEB / key / "tasks.txt").write_text("\n".join(done) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data()
    else:
        embed(sys.argv[2:] or list(ENC))
