"""Does the local language model add to the champion on the fresh English tasks? Plan: research/idea_notes.md.

    ../.venv/bin/python fresh_llm.py replay    # ten stored answers of run 336 again: is it still the same model?
    ../.venv/bin/python fresh_llm.py ask       # 150 test rows of each task; resumes; prints no scores
    ../.venv/bin/python fresh_llm.py report    # the planned comparison, once all answers are there
    ../.venv/bin/python fresh_llm.py ask-rest  # all further test rows; resumes; prints no scores
    ../.venv/bin/python fresh_llm.py unsure    # on those rows: ask only when the champion is unsure

The prompt is that of run 336 (xp_llm.py): description, class names, the 8 nearest stored examples with their labels,
the text. The questions go through the batchli gate, which shares the model with everybody else, one question at a time. LLM_API_KEY holds the key of the gate.
Tasks with more than 26 classes are left out, because the answer is one letter."""
import json
import math
import os
import sys
import time
import urllib.error

os.environ["LLM_URL"] = os.environ.get("LLM_URL", "http://127.0.0.1:9931/v1/chat/completions")
os.environ.setdefault("LLM_MODEL", "unsloth/Qwen4-35B-A3B-GGUF:IQ4_XS")

import numpy as np
import torch

import xp_llm
from ideas import Task
from ideas_x import split_index, texts
from prep_fresh import SOURCES, TEXTS

HERE = xp_llm.HERE
OUT = HERE / "results" / "fresh_llm"
N, WEIGHT, FLOOR, UNSURE = 150, 0.10, 1e-4, 0.90
STANCE = {"0": "none (neither in favour nor against)", "1": "against", "2": "in favour"}
# class names from the datasets' own label lists or cards, checked against training texts
TASKS = {
    "BBCNews": ("Topic of a BBC news article.", {"0": "tech", "1": "business", "2": "sport", "3": "entertainment", "4": "politics"}),
    "StudentQuestions": ("School subject of an exam question.", {"0": "Biology", "1": "Chemistry", "2": "Maths", "3": "Physics"}),
    "HateSpeechOffensive": ("Is a tweet hate speech, offensive language, or neither?", {"0": "hate speech", "1": "offensive language", "2": "neither"}),
    "InsincereQuestions": ("Is a question asked on Quora sincere, or insincere (a statement in disguise, loaded or disparaging)?", {"0": "valid question", "1": "insincere question"}),
    "OneStopEnglish": ("Reading level of a news article rewritten for learners of English.", {"0": "Elementary", "1": "Intermediate", "2": "Advanced"}),
    "TweetIrony": ("Is a tweet ironic?", {"0": "not ironic", "1": "ironic"}),
    "TweetOffensive": ("Is a tweet offensive?", {"0": "not offensive", "1": "offensive"}),
    "TweetHate": ("Is a tweet hateful towards women or immigrants?", {"0": "not hateful", "1": "hateful"}),
    "TweetEmoji": ("Which emoji did the author put into this tweet? The emoji was removed.", dict(zip(map(str, range(20)), "❤ 😍 😂 💕 🔥 😊 😎 ✨ 💙 😘 📷 🇺🇸 ☀ 💜 😉 💯 😁 🎄 📸 😜".split()))),
    "StanceAbortion": ("Stance of a tweet towards the legalization of abortion.", STANCE),
    "StanceClimate": ("Stance of a tweet towards the claim that climate change is a real concern.", STANCE),
    "StanceFeminist": ("Stance of a tweet towards the feminist movement.", STANCE),
    "Acceptability": ("Is an English sentence grammatically acceptable?", {"0": "unacceptable", "1": "acceptable"}),
    "FinanceTweetSentiment": ("Sentiment of a finance tweet.", {"0": "bearish", "1": "bullish", "2": "neutral"}),
    "FinanceTweetTopic": ("Topic of a finance tweet.", dict(zip(map(str, range(20)), (
        "Analyst Update|Fed, Central Banks|Company, Product News|Treasuries, Corporate Debt|Dividend|Earnings|Energy, Oil|Financials|"
        "Currencies|General News, Opinion|Gold, Metals, Materials|IPO|Legal, Regulation|M&A, Investments|Macro|Markets|Politics|"
        "Personnel Change|Stock Commentary|Stock Movement").split("|")))),
    "PubMedSentenceRole": ("Role of a sentence in the abstract of a medical trial.", {}),
    "MedicalAbstracts": ("Condition that a medical abstract is about.", {"1": "neoplasms", "2": "digestive system diseases", "3": "nervous system diseases", "4": "cardiovascular diseases", "5": "general pathological conditions"}),
    "SymptomDiagnosis": ("Diagnosis that fits a patient's description of symptoms.", {}),
    "ClimateDetection": ("Is a paragraph from a company report about climate?", {"0": "no", "1": "yes"}),
    "EnvironmentalClaims": ("Does a sentence from a company text make an environmental claim?", {"0": "no", "1": "yes"}),
    "Clickbait": ("Is a headline clickbait?", {"0": "not clickbait", "1": "clickbait"}),
    "FakeNews": ("Is a news article fake or true?", {"0": "fake", "1": "true"}),
    "Jailbreak": ("Is a prompt to a chatbot benign, or a jailbreak attempt?", {}),
    "PromptInjection": ("Is an input to a language model a prompt injection?", {"0": "legitimate input", "1": "prompt injection"}),
    "SupremeCourtIssue": ("Issue area of a decision of the Supreme Court of the United States.", dict(zip(map(str, range(13)), (
        "Criminal Procedure|Civil Rights|First Amendment|Due Process|Privacy|Attorneys|Unions|Economic Activity|Judicial Power|"
        "Federalism|Interstate Relations|Federal Taxation|Miscellaneous").split("|")))),
}


def load(name):
    """(task, function row → prompt, number of rows to ask)."""
    desc, names = TASKS[name]
    t = Task(f"fresh/FR_{name}", 0)
    ts, _, tt = texts(t)
    raw = json.loads((TEXTS / f"FR_{name}.json").read_text())["label_names"]
    labels = [names[raw[s]] if names else raw[s] for s in split_index.seen]
    if len(labels) != t.K or t.K > 26 or len(set(labels)) != t.K:
        raise ValueError(f"{name}: {len(labels)} class names for {t.K} classes")
    opts = "\n".join(f"{xp_llm.LET[k]}. {labels[k]}" for k in range(t.K))

    def prompt(i):
        near = torch.argsort(t.xs @ t.xt[i], descending=True)[:8].tolist()[::-1]                     # most similar last
        shots = "\n\n".join(f"Text: {xp_llm.clip(ts[j], 600)}\nAnswer: {xp_llm.LET[int(t.ys[j])]}" for j in near)
        return (f"Task: {desc}\n\nOptions:\n{opts}\n\nLabelled examples:\n\n{shots}\n\n"
                f"Text: {xp_llm.clip(tt[i])}\nAnswer with the letter of the correct option only.")
    return t, prompt, len(tt)


def question(prompt, k):
    """One answer; waits and asks again if the gate or the model is away."""
    for wait in (30, 120, 600, 1800, 0):
        try:
            return xp_llm.ask(prompt, k)
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if not wait or getattr(e, "code", 0) in (400, 401, 403):               # asking again would not help
                raise
            print(f"  no answer ({type(e).__name__}: {e}); next try in {wait} s", flush=True)
            time.sleep(wait)


def ask(first=0, last_row=N):
    OUT.mkdir(parents=True, exist_ok=True)
    work, done = {n: load(n) for n in TASKS}, {}
    for n in work:
        p = OUT / f"{n}.jsonl"
        done[n] = {json.loads(l)["row"] for l in p.read_text().splitlines()} if p.exists() else set()
    todo = [(i, n) for i in range(first, last_row) for n in work if i < work[n][2] and i not in done[n]]           # all tasks in step
    t0 = last = time.time()
    print(f"{len(work)} tasks, {len(todo)} questions to ask", flush=True)
    for q, (i, n) in enumerate(todo, 1):
        t, prompt, _ = work[n]
        p = question(prompt(i), t.K)
        with open(OUT / f"{n}.jsonl", "a") as f:
            f.write(json.dumps({"row": i, "p": [float(f"{v:.6g}") for v in p]}) + "\n")
        if time.time() - last > 60 or q == len(todo):
            last = time.time()
            print(f"{q} of {len(todo)} answered, {last - t0:.0f} s spent, about {(last - t0) / q * (len(todo) - q):.0f} s left", flush=True)


def replay():
    torch.set_default_dtype(torch.float64)
    from ideas_x import label_names
    for name in ("NewsClassification.v2", "ImdbClassification.v2"):
        old = np.load(HERE / "results" / "xp" / "336" / f"bge__{name}.npz")["P"]
        t = Task(name, 0)
        ts, _, tt = texts(t)
        opts = "\n".join(f"{xp_llm.LET[k]}. {s}" for k, s in enumerate(label_names(t)))
        for i in range(5):
            near = torch.argsort(t.xs @ t.xt[i], descending=True)[:8].tolist()[::-1]
            shots = "\n\n".join(f"Text: {xp_llm.clip(ts[j], 600)}\nAnswer: {xp_llm.LET[int(t.ys[j])]}" for j in near)
            s = time.time()
            p = xp_llm.ask(f"Task: {xp_llm.description(t)}\n\nOptions:\n{opts}\n\nLabelled examples:\n\n{shots}\n\nText: "
                           f"{xp_llm.clip(tt[i])}\nAnswer with the letter of the correct option only.", t.K)
            print(name, i, "stored", old[i].round(3), "now", p.round(3), f"{time.time() - s:.1f} s", flush=True)


def report():
    import champion as c
    log2 = lambda P: np.log2(np.clip(P, 1e-12, 1))
    rng, out = np.random.default_rng(3), {}
    bits = lambda L, y: float(-(L - np.log2(np.exp2(L).sum(1, keepdims=True)))[np.arange(len(y)), y].mean())
    for n in TASKS:
        a = sorted((json.loads(l) for l in (OUT / f"{n}.jsonl").read_text().splitlines()), key=lambda r: r["row"])
        a = [r for r in a if r["row"] < N]
        z = np.load(c.OUT / "loo" / "fresh" / f"FR_{n}_s0.npz")
        m = min(N, len(z["y_test"]))
        if [r["row"] for r in a] != list(range(m)):
            raise SystemExit(f"{n}: {len(a)} of {m} answers")
        y, Q = z["y_test"][:m].astype(int), log2(np.maximum(np.array([r["p"] for r in a]), FLOOR))
        e = np.array([np.logaddexp.reduce(z[f"ll_{f}"]) - math.log(len(z[f"ll_{f}"])) for f in c.FAMS])
        w = np.exp(e - e.max()) / np.exp(e - e.max()).sum()
        champ, fused = log2(sum(v * z[f"P_{f}"][:m] for v, f in zip(w, c.FAMS))), log2(z["P_j_me5l_m3_tap"][:m])
        shuffled, top = Q.copy(), champ.argmax(1)
        for k in set(top):
            i = np.flatnonzero(top == k)
            shuffled[i] = Q[rng.permutation(i)]
        out[n] = dict(K=Q.shape[1], rows=m, source=SOURCES[n][0], champion=bits(champ, y), blend=bits(champ + WEIGHT * Q, y),
                      shuffled=bits(champ + WEIGHT * shuffled, y), words=bits(champ + WEIGHT * log2(z["P_lexlr"][:m]), y),
                      fused=bits(fused, y), fused_blend=bits(fused + WEIGHT * Q, y), model_accuracy=float((Q.argmax(1) == y).mean()),
                      champion_accuracy=float((champ.argmax(1) == y).mean()),
                      blend_accuracy=float(((champ + WEIGHT * Q).argmax(1) == y).mean()))
        r = out[n]
        print(f"{n:22s} K={r['K']:2d} champion {r['champion']:.4f} blend {r['blend']:.4f} change {r['blend'] - r['champion']:+.4f}  "
              f"accuracy: model {r['model_accuracy']:.2f} champion {r['champion_accuracy']:.2f} blend {r['blend_accuracy']:.2f}")
    for a, b in (("blend", "champion"), ("shuffled", "champion"), ("words", "champion"), ("fused_blend", "fused")):
        x, g = np.array([r[a] - r[b] for r in out.values()]), np.array([r["source"] for r in out.values()])
        se = math.sqrt(sum((x[g == s] - x.mean()).sum() ** 2 for s in set(g))) / len(x)
        up, n = int((x < 0).sum()), int((x != 0).sum())
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(max(up, n - up), n + 1)) / 2 ** n) if n else 1.0
        print(f"{a} − {b}: {x.mean():+.4f} ± {se:.4f} (by source), better on {up}/{n}, sign test p = {p:.2g}")
    (HERE / "results" / "fresh_llm.json").write_text(json.dumps(out, indent=1) + "\n")


def unsure():
    """Rows from N on: the blend for every row, or only where the champion's top probability is below UNSURE."""
    import champion as c
    out = {}
    for n in TASKS:
        a = {r["row"]: r["p"] for r in map(json.loads, (OUT / f"{n}.jsonl").read_text().splitlines())}
        z = np.load(c.OUT / "loo" / "fresh" / f"FR_{n}_s0.npz")
        y = z["y_test"].astype(int)[N:]
        missing = [i for i in range(N, N + len(y)) if i not in a]
        if missing:
            raise SystemExit(f"{n}: {len(missing)} of {len(y)} answers missing")
        Q = np.log2(np.maximum(np.array([a[i] for i in range(N, N + len(y))]), FLOOR))
        e = np.array([np.logaddexp.reduce(z[f"ll_{f}"]) - math.log(len(z[f"ll_{f}"])) for f in c.FAMS])
        w = np.exp(e - e.max()) / np.exp(e - e.max()).sum()
        P = np.clip(sum(v * z[f"P_{f}"][N:] for v, f in zip(w, c.FAMS)), 1e-12, 1)
        L = np.log2(P / P.sum(1, keepdims=True))
        B = L + WEIGHT * Q
        B -= np.log2(np.exp2(B).sum(1, keepdims=True))
        r, asked = np.arange(len(y)), np.exp2(L).max(1) < UNSURE
        out[n] = dict(rows=len(y), source=SOURCES[n][0], champion=float(-L[r, y].mean()), always=float(-B[r, y].mean()),
                      unsure=float(-np.where(asked[:, None], B, L)[r, y].mean()), asked=float(asked.mean()))
        o = out[n]
        print(f"{n:22s} rows {len(y):4d} champion {o['champion']:.4f} always {o['always'] - o['champion']:+.4f} "
              f"unsure {o['unsure'] - o['champion']:+.4f} asked {o['asked']:.2f}")
    for a, b in (("unsure", "champion"), ("always", "champion"), ("unsure", "always")):
        x, g = np.array([o[a] - o[b] for o in out.values()]), np.array([o["source"] for o in out.values()])
        se = math.sqrt(sum((x[g == s] - x.mean()).sum() ** 2 for s in set(g))) / len(x)
        up, n = int((x < 0).sum()), int((x != 0).sum())
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(max(up, n - up), n + 1)) / 2 ** n) if n else 1.0
        print(f"{a} − {b}: {x.mean():+.4f} ± {se:.4f} (by source), better on {up}/{n}, sign test p = {p:.2g}")
    print(f"questions asked: {np.mean([o['asked'] for o in out.values()]):.2f} of the texts, mean over tasks")
    (HERE / "results" / "fresh_llm_unsure.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    {"ask": ask, "ask-rest": lambda: ask(N, 10 ** 6), "replay": replay, "report": report, "unsure": unsure}[sys.argv[1]]()
