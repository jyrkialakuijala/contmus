"""LLM baselines through the local llama-server (Qwen4-35B-A3B, thinking off), on a fixed
subset of test examples (the first N of the split's test rows), scored in bits per label
with p(class) from the first-token logprobs over option letters (floor 1e-4, renormalized):

  335  zero-shot: the task's MTEB description, the label names, the text
  336  few-shot with retrieved neighbours: the 8 nearest stored examples (BGE) with labels

Compared with the reference and LR on the same rows (from the idea-0 dump).

    python3 xp_llm.py EXP TASK [--n 150]
"""
import os
import argparse
import json
import pathlib
import string
import urllib.request

import numpy as np
import torch

from ideas import Task
from ideas_x import label_names, texts

HERE = pathlib.Path(__file__).parent
URL = os.environ.get("LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")   # the llama-server moved from 34603
LET = string.ascii_uppercase


def ask(prompt, k):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 1, "temperature": 0,
            "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    if os.environ.get("LLM_MODEL"):                                       # a server with several models wants its name
        body["model"] = os.environ["LLM_MODEL"]
    key = os.environ.get("LLM_API_KEY")                                    # the batchli gate wants one; never stored here
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    p = np.full(k, 1e-4)
    for e in top:
        tok = e["token"].strip()
        if len(tok) == 1 and tok in LET[:k]:
            p[LET.index(tok)] = max(p[LET.index(tok)], np.exp(e["logprob"]))
    return p / p.sum()


def clip(s, n=1500):
    return s if len(s) <= n else s[:n] + " …"


def description(t):
    import mteb
    return mteb.get_task(t.name.split("/")[-1]).metadata.description.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["335", "336"])
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=150)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    t = Task(args.name, 0)
    if t.K > 26:
        print("skip: more than 26 classes"); return
    ts, tv, tt = texts(t)
    names = label_names(t)
    desc = description(t)
    opts = "\n".join(f"{LET[k]}. {names[k]}" for k in range(t.K))
    n = min(args.n, len(tt))

    def run(qx, qt):
        P = []
        for i in range(len(qt)):
            if args.exp == "335":
                prompt = (f"Task: {desc}\n\nOptions:\n{opts}\n\nText:\n{clip(qt[i])}\n\n"
                          f"Answer with the letter of the correct option only.")
            else:
                sim = t.xs @ qx[i]
                nb = torch.argsort(sim, descending=True)[:8].tolist()[::-1]     # most similar last
                shots = "\n\n".join(f"Text: {clip(ts[j], 600)}\nAnswer: {LET[int(t.ys[j])]}" for j in nb)
                prompt = (f"Task: {desc}\n\nOptions:\n{opts}\n\nLabelled examples:\n\n{shots}\n\n"
                          f"Text: {clip(qt[i])}\nAnswer with the letter of the correct option only.")
            P.append(ask(prompt, t.K))
        return np.array(P)
    P = run(t.xt[:n], tt[:n])
    nv = min(50, len(tv))
    Pv, yv = run(t.xv[:nv], tv[:nv]), t.yv[:nv].cpu().numpy()
    temper = lambda Q, T: (lambda L: np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True))(np.log(Q) / T)
    Ts = np.exp(np.linspace(np.log(0.5), np.log(30), 40))
    Tb = Ts[int(np.argmin([-np.log2(temper(Pv, T)[np.arange(nv), yv]).mean() for T in Ts]))]
    y = t.yt[:n].cpu().numpy()
    bits = -np.log2(P[np.arange(n), y])
    d = np.load(HERE / "results" / "ideas" / "0" / f"bge__{t.name}_s0.npz")
    nl = lambda p: -np.log2(np.clip(p, 1e-12, 1))
    g = int(np.argmin(nl(d["ref_v"]).mean(1)))
    gl = int(np.argmin(nl(d["lr_v"]).mean(1)))
    Pc = temper(P, Tb)
    res = {"task": t.name, "n": n, "K": t.K, "llm_bits": float(bits.mean()),
           "llm_bits_cal": float(-np.log2(Pc[np.arange(n), y]).mean()), "T": float(Tb),
           "llm_acc": float((P.argmax(1) == y).mean()),
           "ref_bits": float(nl(d["ref_t"][g, :n]).mean()), "lr_bits": float(nl(d["lr_t"][gl, :n]).mean()),
           "names": names}
    out = HERE / "results" / "xp" / args.exp
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"bge__{t.name}.json", "w"), indent=1)
    np.savez_compressed(out / f"bge__{t.name}.npz", P=P, Pv=Pv, T=Tb)
    print(json.dumps(res)[:300])


if __name__ == "__main__":
    main()
