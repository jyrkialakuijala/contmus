"""Recover the 16 shared level weights c of "LR + 16 levels, shared c" per MTEB
task: refit the validation-chosen setting (C, C_c, T, a, read from the dump of
the --low-c sweep) on the same split, and check Σ|c| against the dump.

    python3 mteb_cvec.py bge 0 1 2 3     # results/sslr/mteb_lowc/bge/*_s<split>.json
    python3 mteb_cvec.py minilm 0
writes results/sslr/cvec_<encoder>.json: task, split, chosen setting, c (16), Σ|c| (dump, refit)
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

import sslr

HERE = pathlib.Path(__file__).parent
M16 = "LR + 16 levels, shared c"


def main():
    enc, splits = sys.argv[1], [int(s) for s in sys.argv[2:]]
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(8)
    out = []
    for s in splits:
        for f in sorted((HERE / "results" / "sslr" / "mteb_lowc" / enc).glob(f"*_s{s}.json")):
            task = f.stem.rsplit("_s", 1)[0]
            tag = json.load(open(f))["res"][M16][0][2]
            kv = dict(p.split("=") for p in tag.split())
            C, Cu, T, a = float(kv["C"]), float(kv["Cc"]), float(kv["T"]), float(kv["a"])
            args = argparse.Namespace(data="mteb", name=task if enc == "bge" else f"{enc}/{task}",
                                      split=s, runs=1)
            xs, ys, *_ = next(sslr.splits(args))
            xs = torch.tensor(xs)
            K = int(ys.max()) + 1
            Y = torch.nn.functional.one_hot(torch.tensor(ys), K).double()
            Fs = sslr.readings(xs, xs, Y, sslr.LADDER, a, False, self_loo=True)
            m = sslr.fit(xs, torch.tensor(ys), Fs, [(C, Cu, T)], False, K, coef="shared")
            c = m.c.detach()[0].numpy()
            out.append(dict(task=task, split=s, tag=tag, c=c.tolist(),
                            size_dump=float(kv["Σ|c|"]), size_refit=float(np.abs(c).sum())))
            print(f"{task[:50]:<52}s{s} {tag:<42} refit Σ|c|={np.abs(c).sum():.2f}  "
                  + " ".join(f"{x:+.2f}" for x in c), flush=True)
    json.dump(out, open(HERE / "results" / "sslr" / f"cvec_{enc}.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
