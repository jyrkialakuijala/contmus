"""Ideas 190/191, step 1: the local LLM proposes keyword / regex rules per task from up to 40
labelled stored examples of split 0 (never validation or test rows). Output:
cache/llm_rules/<task>.json = [{"pattern": regex, "label": name}, …] (compiling, ≤ 12).

    python3 xp_rules.py [TASK …]
"""
import os
import json
import pathlib
import re
import sys
import urllib.request

import numpy as np
import torch

from ideas import Task
from ideas_x import label_names, texts

HERE = pathlib.Path(__file__).parent
OUT = HERE / "cache" / "llm_rules"
URL = os.environ.get("LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")   # the llama-server moved from 34603


def ask(prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 900, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"]


def main():
    torch.set_default_dtype(torch.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or sorted(p.stem for p in (HERE / "cache" / "mteb_texts").glob("*.json") if not p.stem.startswith("_"))
    for name in names:
        out = OUT / f"{name}.json"
        if out.exists():
            continue
        t = Task(name, 0)
        ts, _, _ = texts(t)
        lab = label_names(t)
        rng = np.random.default_rng(0)
        y = t.ys.cpu().numpy()
        per = max(2, 40 // t.K)
        idx = np.concatenate([rng.permutation(np.flatnonzero(y == k))[:per] for k in range(t.K)])[:60]
        rng.shuffle(idx)
        ex = "\n\n".join(f"Label: {lab[y[i]]}\nText: {ts[i][:400]}" for i in idx)
        prompt = (f"Here are labelled examples from a text classification task with labels "
                  f"{', '.join(map(str, lab))}.\n\n{ex}\n\nPropose up to 12 case-insensitive Python regular "
                  f"expressions whose presence in a text is evidence for one particular label. Prefer short, "
                  f"general keyword patterns. Reply with only a JSON list of objects "
                  f'{{"pattern": "...", "label": "..."}}.')
        try:
            txt = ask(prompt)
            js = json.loads(txt[txt.index("["): txt.rindex("]") + 1])
        except Exception as e:
            print(name, "failed", e, flush=True)
            js = []
        rules = []
        for r in js:
            try:
                re.compile(r["pattern"], re.I)
                rules.append({"pattern": r["pattern"], "label": str(r.get("label", ""))})
            except Exception:
                pass
        json.dump(rules[:12], open(out, "w"), indent=1)
        print(name, len(rules), flush=True)


if __name__ == "__main__":
    main()
