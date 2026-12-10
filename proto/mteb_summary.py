"""Summarize the MTEB sweep: the sslr.py dumps in results/sslr/mteb/<task>.json.

Per task: test bits/label of every model. Over tasks: mean and median of the
difference to logistic regression, the relative difference (Δ / LR bits),
and how often each model is better than LR and than one temperature, c = 1;
also +1.01/−0.01 against c = 1 directly.

    python3 mteb_summary.py > results/results_sslr_mteb.txt
"""
import json
import pathlib

import numpy as np

DIR = pathlib.Path(__file__).parent / "results" / "sslr" / "mteb"


def main():
    rows = {}
    for f in sorted(DIR.glob("*.json")):
        d = json.load(open(f))
        rows[f.stem] = {k: v[0] for k, v in d["res"].items()}   # one run: (bits, acc, chosen)
    models = list(next(iter(rows.values())).keys())
    lr, c1 = "logistic regression", "LR + one temperature, c = 1"
    bits = {m: np.array([rows[t][m][0] for t in rows]) for m in models}
    acc = {m: np.array([rows[t][m][1] for t in rows]) for m in models}
    n = len(rows)

    print(f"MTEB sweep: {n} English classification tasks, BGE base, one split each "
          f"(≤ 750 stored + 250 validation, ≤ 1000 test)\n")
    print(f"{'model':<34}{'mean bits':>10}{'acc':>7}{'Δ vs LR':>10}{'± se':>7}{'median':>8}"
          f"{'rel.':>8}{'< LR':>7}{'< c=1':>7}")
    for m in models:
        dd = bits[m] - bits[lr]
        rel = dd / np.maximum(bits[lr], 1e-9)
        print(f"{m:<34}{bits[m].mean():>10.4f}{100 * acc[m].mean():>6.1f}%{dd.mean():>+10.4f}"
              f"{dd.std() / np.sqrt(n):>7.4f}{np.median(dd):>+8.4f}{100 * rel.mean():>+7.1f}%"
              f"{(dd < 0).sum():>4}/{n}{(bits[m] < bits[c1]).sum():>4}/{n}")
    mc = "LR + τ, 2τ fixed +1.01/-0.01"
    if mc in bits:
        dd = bits[mc] - bits[c1]
        print(f"\n+1.01/−0.01 against c = 1 (each with its own validation-chosen τ, C, a): "
              f"mean {dd.mean():+.5f} ± {dd.std() / np.sqrt(n):.5f}, median {np.median(dd):+.5f}, "
              f"better on {(dd < 0).sum()}, worse on {(dd > 0).sum()} of {n}")

    print(f"\nper task, test bits/label (LR, then difference to LR)\n")
    short = {m: m.replace("LR + ", "").replace("logistic regression", "LR")[:16] for m in models}
    print(f"{'task':<52}" + "".join(f"{short[m]:>17}" for m in models))
    for t in rows:
        b = [rows[t][m][0] for m in models]
        print(f"{t[:51]:<52}{b[0]:>17.4f}" + "".join(f"{x - b[0]:>+17.4f}" for x in b[1:]))


if __name__ == "__main__":
    main()
