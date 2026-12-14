"""Idea 413, translate-test: the stored and query texts of the multilingual parallel tasks
(MASSIVE intent, SIB200) in de, fi, zh, sw translated to English by the local LLM, embedded
with English BGE base into cache/mteb/ml_trans/, then reference and LR (2610 / 2611 with
ENCS=ml_trans) against the same tasks on BGE-M3 and on English BGE without translation
(ml_bgeen, 416).

Translations are cached per text (cache/mteb_texts_trans/<task>.json) so a stopped run resumes.
Needs the llama-server on 127.0.0.1:8080 (LLM_URL); waits for it.

    python3 xp_translate.py [--device cuda]
"""
import os
import argparse
import json
import pathlib
import time
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).parent
URL = os.environ.get("LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")   # the llama-server moved from 34603
TASKS = [f"{d}_{l}" for d in ("MLMassiveIntent", "MLSIB200") for l in ("de", "fi", "zh", "sw")]
NAMES = {"de": "German", "fi": "Finnish", "zh": "Chinese", "sw": "Swahili"}
OUT = HERE / "cache" / "mteb_texts_trans"


def ask(lines, lang):
    body = "\n".join(f"{i + 1}. {s.replace(chr(10), ' ')}" for i, s in enumerate(lines))
    msg = (f"Translate each numbered {NAMES[lang]} line into English. Answer with exactly {len(lines)} "
           f"numbered lines in the same order and nothing else.\n\n{body}")
    req = {"messages": [{"role": "user", "content": msg}], "temperature": 0, "max_tokens": 120 * len(lines),
           "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(URL, json.dumps(req).encode(), {"Content-Type": "application/json"})
    txt = json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["message"]["content"]
    out = {}
    for line in txt.strip().splitlines():
        head, _, rest = line.strip().partition(". ")
        if head.isdigit() and rest:
            out[int(head) - 1] = rest.strip()
    return [out.get(i) for i in range(len(lines))]


def ask_retry(lines, lang, tries=4):
    """ask() with retries on server errors (HTTP 500, timeouts): 30, 60, 120 s apart; None-filled
    when all fail, so the caller falls back to one line at a time and then to the source text."""
    for k in range(tries):
        try:
            return ask(lines, lang)
        except Exception as e:                                 # noqa: BLE001 (server or network)
            print(f"  server error ({e!r:.120}), retry {k + 1}/{tries}", flush=True)
            if k + 1 < tries:
                time.sleep(30 * 2 ** k)
    return [None] * len(lines)


def wait_server():
    while True:
        try:
            urllib.request.urlopen(URL.replace("/chat/completions", "/models"), timeout=5)
            return
        except Exception:
            time.sleep(300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    wait_server()
    for task in TASKS:
        src = json.load(open(HERE / "cache" / "mteb_texts" / f"{task}.json"))
        tx = src["tr"] + src["te"]
        p = OUT / f"{task}.json"
        tr = json.load(open(p)) if p.exists() else [None] * len(tx)
        lang = task.rsplit("_", 1)[1]
        B = 10
        t0 = last = time.time()
        done0 = sum(1 for x in tr if x)
        for i in range(0, len(tx), B):
            if all(tr[i:i + B]):
                continue
            got = ask_retry(tx[i:i + B], lang)
            for k, g in enumerate(got):
                if g is None:                                  # misaligned answer: one at a time
                    g = ask_retry([tx[i + k]], lang, tries=2)[0] or tx[i + k]
                tr[i + k] = g
            json.dump(tr, open(p, "w"), ensure_ascii=False)
            if time.time() - last >= 60:
                last = time.time()
                done = sum(1 for x in tr if x)
                rate = (done - done0) / (last - t0)
                print(f"  {task}: {done}/{len(tx)} translated, {last - t0:.0f} s, "
                      f"about {(len(tx) - done) / max(rate, 1e-9) / 60:.0f} min left for this task; "
                      f"e.g. {tr[i]!r:.80}", flush=True)
        print(task, "translated", flush=True)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-base-en-v1.5", device=args.device)
    d = HERE / "cache" / "mteb" / "ml_trans"
    d.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        tr = json.load(open(OUT / f"{task}.json"))
        y = np.array(json.load(open(HERE / "cache" / "mteb_texts" / f"{task}.json"))["y"])
        x = m.encode(tr, batch_size=32, normalize_embeddings=True).astype(np.float64)
        h = len(y) // 2
        np.savez_compressed(d / f"{task}.npz", xtr=x[:h], ytr=y[:h], xte=x[h:], yte=y[h:])
    (d / "tasks.txt").write_text("\n".join(TASKS) + "\n")


if __name__ == "__main__":
    main()
