"""Fresh English pool: public datasets whose source is in no earlier pool (development, legal and
non-legal held-out, small_legal), for one test of the frozen recommended model.

    ../.venv/bin/python prep_fresh.py texts      # download, filter, split → cache/mteb_texts/FR_<task>.json
    ../.venv/bin/python prep_fresh.py embed      # BGE, e5, me5l, bge-m3 and the me5l layer-16 tap, on the GPU
    ../.venv/bin/python prep_fresh.py embed ml_bgeen   # the same encoders for the 43 multilingual tasks

Sampling and filters are those of prep_nonlegal.py: rng 7, at most 2000 rows, halves for training and
test, classes with fewer than 10 sampled rows dropped, a task dropped if it has fewer than 100 rows or more
than 2 % of its texts occur in an earlier pool or an earlier task of this one. SOURCES was fixed before any score.
Embeddings: cache/mteb/fresh/ (BGE), cache/mteb/<encoder>/ (the others)."""
import argparse
import json
import os
import time

import numpy as np

from prep_nonlegal import CAP, DIR, ENC, MIN_CLASS, TEXTS, norm

POOL = DIR / "fresh"
# name: (repository, configuration, text column, label column)
SOURCES = {
    "BBCNews": ("SetFit/bbc-news", None, "text", "label"),
    "StudentQuestions": ("SetFit/student-question-categories", None, "text", "label"),
    "HateSpeechOffensive": ("SetFit/hate_speech_offensive", None, "text", "label"),
    "InsincereQuestions": ("SetFit/insincere-questions", None, "text", "label"),
    "OneStopEnglish": ("SetFit/onestop_english", None, "text", "label"),
    "TweetIrony": ("cardiffnlp/tweet_eval", "irony", "text", "label"),
    "TweetOffensive": ("cardiffnlp/tweet_eval", "offensive", "text", "label"),
    "TweetHate": ("cardiffnlp/tweet_eval", "hate", "text", "label"),
    "TweetEmoji": ("cardiffnlp/tweet_eval", "emoji", "text", "label"),
    "StanceAbortion": ("cardiffnlp/tweet_eval", "stance_abortion", "text", "label"),
    "StanceClimate": ("cardiffnlp/tweet_eval", "stance_climate", "text", "label"),
    "StanceFeminist": ("cardiffnlp/tweet_eval", "stance_feminist", "text", "label"),
    "ClincIntent": ("clinc/clinc_oos", "plus", "text", "intent"),
    "Acceptability": ("nyu-mll/glue", "cola", "sentence", "label"),
    "RottenTomatoes": ("cornell-movie-review-data/rotten_tomatoes", None, "text", "label"),
    "FinanceTweetSentiment": ("zeroshot/twitter-financial-news-sentiment", None, "text", "label"),
    "FinanceTweetTopic": ("zeroshot/twitter-financial-news-topic", None, "text", "label"),
    "PubMedSentenceRole": ("armanc/pubmed-rct20k", None, "text", "label"),
    "MedicalAbstracts": ("TimSchopf/medical_abstracts", None, "medical_abstract", "condition_label"),
    "SymptomDiagnosis": ("gretelai/symptom_to_diagnosis", None, "input_text", "output_text"),
    "NewsCategory": ("heegyu/news-category-dataset", None, "headline", "category"),
    "ClimateDetection": ("climatebert/climate_detection", None, "text", "label"),
    "ClimateSentiment": ("climatebert/climate_sentiment", None, "text", "label"),
    "ClimateSpecificity": ("climatebert/climate_specificity", None, "text", "label"),
    "EnvironmentalClaims": ("climatebert/environmental_claims", None, "text", "label"),
    "Clickbait": ("marksverdhei/clickbait_title_classification", None, "title", "clickbait"),
    "FakeNews": ("GonzaloA/fake_news", None, "text", "label"),
    "CustomerSupport": ("bitext/Bitext-customer-support-llm-chatbot-training-dataset", None, "instruction", "intent"),
    "Jailbreak": ("jackhhao/jailbreak-classification", None, "prompt", "type"),
    "PromptInjection": ("deepset/prompt-injections", None, "text", "label"),
    "PhishingEmail": ("zefang-liu/phishing-email-dataset", None, "Email Text", "Email Type"),
    "SupremeCourtIssue": ("coastalcph/lex_glue", "scotus", "text", "label"),
    "ContractProvision": ("coastalcph/lex_glue", "ledgar", "text", "label"),
}


def make_texts():
    import datasets
    datasets.disable_progress_bars()
    seen = set()
    for p in TEXTS.glob("*.json"):
        if not p.name.startswith(("_", "FR_")):
            d = json.loads(p.read_text())
            seen |= {norm(s) for s in d["tr"] + d["te"]}
    print(f"{len(seen)} texts in the earlier pools", flush=True)
    done, log, t0 = [], {}, time.time()
    for name, (repo, config, ctext, clabel) in SOURCES.items():
        try:
            texts, labels = [], []
            for split in datasets.load_dataset(repo, config).values():
                texts += list(split[ctext])
                labels += ["" if v is None else str(v) for v in split[clabel]]
        except Exception as e:
            log[name] = f"FAILED {type(e).__name__}: {str(e)[:150]}"
            print(f"[{time.time() - t0:.0f} s] {name}: {log[name]}", flush=True)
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
        log[name] = (f"{len(texts)} rows → {len(T)}, K={len(names)}, {np.median([len(s.split()) for s in T] or [0]):.0f} "
                     f"words, {100 * dup:.1f} % seen before{'' if ok else '  → DROPPED'}")
        print(f"[{time.time() - t0:.0f} s] {name}: {log[name]}", flush=True)
        if not ok:
            continue
        seen |= {norm(s) for s in T}
        h, key = len(T) // 2, "FR_" + name
        (TEXTS / f"{key}.json").write_text(json.dumps(
            {"tr": T[:h], "te": T[h:], "ytr": y[:h].tolist(), "yte": y[h:].tolist(), "label_names": names.tolist()}))
        done.append(key)
    POOL.mkdir(parents=True, exist_ok=True)
    (POOL / "tasks.txt").write_text("\n".join(sorted(done)) + "\n")
    (DIR.parent.parent / "results" / "fresh_pool.json").write_text(json.dumps(log, indent=1) + "\n")
    print(len(done), "tasks", flush=True)


def embed(pool):
    import torch
    from sentence_transformers import SentenceTransformer
    from big_enc_family import embed_pools
    from midlayer_screen import cache_taps
    tasks = sorted(set((DIR / pool / "tasks.txt").read_text().split()))
    for k, out, prefix in (("bge", DIR / pool, ""), ("e5", DIR / "e5", "query: ")):
        if all((out / f"{n}.npz").exists() for n in tasks):
            continue
        m = SentenceTransformer(ENC[k], device="cuda")
        if k == "bge":
            m.max_seq_length = 512
        for i, n in enumerate(tasks):
            if not (out / f"{n}.npz").exists():
                d = json.loads((TEXTS / f"{n}.json").read_text())
                x = m.encode([prefix + s for s in d["tr"] + d["te"]], batch_size=16, normalize_embeddings=True,
                             show_progress_bar=False).astype(np.float64)
                h, tmp, ref = len(d["tr"]), out / f"{n}.tmp.npz", d
                if k != "bge":
                    with np.load(DIR / pool / f"{n}.npz") as z:
                        ref = {q: z[q] for q in ("ytr", "yte")}
                np.savez_compressed(tmp, xtr=x[:h], ytr=np.array(ref["ytr"]), xte=x[h:], yte=np.array(ref["yte"]))
                os.replace(tmp, out / f"{n}.npz")
            print(f"{k} {i + 1}/{len(tasks)} {n}", flush=True)
        del m
        torch.cuda.empty_cache()
    embed_pools([pool])
    cache_taps("intfloat/multilingual-e5-large", "query: ", 16, "me5l_L16", "me5l_max", [pool])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["texts", "embed"])
    ap.add_argument("pool", nargs="?", default="fresh", help="embed: the pool under cache/mteb/")
    a = ap.parse_args()
    make_texts() if a.what == "texts" else embed(a.pool)
