"""Question-weighted sentence means for the LegalBench tasks: cache/mteb/<pool>_asks/<task>.npz,
X (rows, 4, 768), unit length: q3, q10 = softmax(β cos(sentence, task description)), β = 3, 10;
x3, x10 = the same with the description of a LegalBench task of another group (control).

    python3 embed_asks.py bge | new"""
import json
import re
import sys

import numpy as np
import torch

from embed_units import embed_units
from embed_windows import DIR, TEXTS, Encoder
from sentence_weights import question_of, segment_mean
from text_units import paragraphs, sentences

pool = sys.argv[1]
legal = [n for n in (DIR / "tasks.txt").read_text().split() if "LegalBench" in n]
own = legal if pool == "bge" else [n for n in (DIR / pool / "tasks.txt").read_text().split() if "LegalBench" in n]
asks = {n: question_of(n) for n in {*legal, *own}}
out = DIR / f"{pool}_asks"
out.mkdir(exist_ok=True)
enc = Encoder("cuda")
kept = 0
for n in own:
    d = json.load(open(TEXTS / f"{n}.json"))
    S = [[s for p in paragraphs(t) for s in sentences(p)] for t in d["tr"] + d["te"]]
    if np.mean([len(s) > 1 for s in S]) < 0.1 or (out / f"{n}.npz").exists():
        continue
    group = re.sub(r"\d|LegalBench.*", "", n)[:6]
    others = [m for m in legal if not m.startswith(group)]
    other = others[own.index(n) % len(others)]
    uniq = {}
    ix = [uniq.setdefault(s, len(uniq)) for q in S for s in q]
    row = torch.tensor([r for r, q in enumerate(S) for _ in q])
    E = torch.as_tensor(embed_units(enc, list(uniq)))[ix]
    V = torch.as_tensor(embed_units(enc, [asks[n], asks[other]]))
    X = torch.stack([segment_mean(E, torch.exp(b * (E @ v - 1)), row, len(S)) for v in V for b in (3, 10)], 1)
    np.savez(out / f"{n}.npz", X=X.numpy().astype(np.float16), multi=np.array([len(s) > 1 for s in S]))
    kept += 1
print(f"{pool}: {kept} new tasks, {len(list(out.glob('*.npz')))} in all", flush=True)
