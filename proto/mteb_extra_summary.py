"""Summarize the MTEB control sweep (sslr.py --extra; results/sslr/mteb_extra/
<task>_s<split>.json; or another directory given as the first argument).

  1. Every model against logistic regression (fine C grid), pooled over all
     task × split pairs and over tasks (split-averaged), with sign tests.
  2. LR + 16 levels against the controls: temperature-scaled LR and the
     LR + kNN probability mixture.
  3. Does the per-task gain replicate across splits? The correlation between
     the split-0 gain and the mean gain over the other splits, and the task
     families.

    python3 mteb_extra_summary.py > results/results_sslr_mteb_extra.txt
"""
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).parent
LR, M16 = "logistic regression", "LR + 16 levels, shared c"
FAMILIES = [("Diversity", "legal: Diversity"), ("SCDBP", "legal: SCDBP/SCDD"),
            ("SCDD", "legal: SCDBP/SCDD"), ("ContractNLI", "legal: ContractNLI"),
            ("CUAD", "legal: CUAD"), ("OPP115", "legal: OPP115"),
            ("LearnedHands", "legal: LearnedHands"), ("LegalBench", "legal: other"),
            ("Wikipedia", "topic: Wikipedia chemistry"), ("Arxiv", "topic: other"),
            ("News", "topic: other"), ("DBpedia", "topic: other"), ("TweetTopic", "topic: other"),
            ("Yahoo", "topic: other"), ("Patent", "topic: other"), ("Toxic", "toxicity"),
            ("Frenk", "toxicity"), ("Emotion", "sentiment/emotion"),
            ("Sentiment", "sentiment/emotion"), ("Imdb", "sentiment/emotion"),
            ("Amazon", "sentiment/emotion"), ("Yelp", "sentiment/emotion"),
            ("Poem", "sentiment/emotion"), ("Financial", "sentiment/emotion")]


def family(t):
    return next((v for k, v in FAMILIES if k in t), "other")


def paired(a, b):
    d = a - b
    nz = d[d != 0]
    sign = stats.binomtest(int((nz < 0).sum()), len(nz)).pvalue if len(nz) else 1.0
    return d.mean(), d.std() / np.sqrt(len(d)), np.median(d), (d < 0).sum(), len(d), sign


def main():
    d = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "sslr" / "mteb_extra"
    res = defaultdict(dict)                    # task -> split -> model -> (bits, acc, tag)
    for f in sorted(d.glob("*_s*.json")):
        t, s = f.stem.rsplit("_s", 1)
        res[t][int(s)] = {k: v[0] for k, v in json.load(open(f))["res"].items()}
    tasks = sorted(res)
    splits = sorted({s for t in tasks for s in res[t]})
    models = list(next(iter(res[tasks[0]].values())).keys())
    pairs = [(t, s) for t in tasks for s in res[t]]
    print(f"MTEB controls: {len(tasks)} tasks, splits {splits}, {len(pairs)} task × split pairs\n")
    B = {m: np.array([res[t][s][m][0] for t, s in pairs]) for m in models}
    A = {m: np.array([res[t][s][m][1] for t, s in pairs]) for m in models}
    tB = {m: np.array([np.mean([res[t][s][m][0] for s in res[t]]) for t in tasks]) for m in models}

    print("1. against logistic regression (C on a fine grid, 0.03 … 3000)\n")
    print(f"{'model':<28}{'bits':>8}{'acc':>7}{'Δ pairs':>10}{'± se':>8}{'median':>9}"
          f"{'better':>11}{'sign p':>9}{'Δ tasks':>10}{'better':>9}{'sign p':>9}")
    for m in models:
        p = paired(B[m], B[LR])
        q = paired(tB[m], tB[LR])
        print(f"{m:<28}{B[m].mean():>8.4f}{100 * A[m].mean():>6.1f}%{p[0]:>+10.4f}{p[1]:>8.4f}"
              f"{p[2]:>+9.4f}{p[3]:>6}/{p[4]:<4}{p[5]:>9.2g}{q[0]:>+10.4f}{q[3]:>5}/{q[4]:<3}{q[5]:>9.2g}")

    print("\n2. LR + 16 levels against the controls (task × split pairs)\n")
    for c in ("LR + temperature scaling", "LR + kNN mixture (prob.)", "LR + 8 levels, shared c",
              "LR + 4 levels, shared c", "gate: LR or 16 levels"):
        if c in B:
            p = paired(B[M16], B[c])
            print(f"  16 levels − {c:<26}{p[0]:>+9.4f} ± {p[1]:.4f}, median {p[2]:+.4f}, "
                  f"16 levels better on {p[3]}/{p[4]}, sign p {p[5]:.2g}")
    if "gate: LR or 16 levels" in res[tasks[0]][splits[0]]:
        g = [res[t][s]["gate: LR or 16 levels"][2] for t, s in pairs]
        print(f"\n  the gate chose the 16 levels on {g.count('16 levels')}/{len(g)} pairs")

    if len(splits) > 1:
        print("\n3. replication across splits\n")
        dd = {t: {s: res[t][s][M16][0] - res[t][s][LR][0] for s in res[t]} for t in tasks}
        both = [t for t in tasks if 0 in dd[t] and len(dd[t]) > 1]
        x0 = np.array([dd[t][0] for t in both])
        xo = np.array([np.mean([v for s, v in dd[t].items() if s != 0]) for t in both])
        r = stats.spearmanr(x0, xo)
        print(f"  Δ(16 levels − LR) on split 0 against the mean over the other splits, "
              f"{len(both)} tasks: Spearman ρ = {r.statistic:+.2f} (p = {r.pvalue:.2g})")
        print(f"  sign agrees on {(np.sign(x0) == np.sign(xo)).sum()}/{len(both)} tasks")
        print(f"\n  {'family':<28}{'tasks':>6}{'mean Δ':>9}{'pairs better':>14}  per split")
        fam = defaultdict(list)
        for t in tasks:
            fam[family(t)].append(t)
        for k, ts in sorted(fam.items(), key=lambda kv: np.mean([np.mean(list(dd[t].values()))
                                                                for t in kv[1]])):
            v = np.concatenate([list(dd[t].values()) for t in ts])
            per = [np.mean([dd[t][s] for t in ts if s in dd[t]]) for s in splits]
            print(f"  {k:<28}{len(ts):>6}{v.mean():>+9.4f}{(v < 0).sum():>8}/{len(v):<5}  "
                  + " ".join(f"{x:+.3f}" for x in per))

    print(f"\nper task, split-averaged Δ to LR (bits/label)\n")
    short = {m: m.replace("LR + ", "").replace("logistic regression", "LR")[:14] for m in models}
    print(f"{'task':<52}{'LR':>8}" + "".join(f"{short[m]:>15}" for m in models[1:]))
    order = np.argsort(tB[M16] - tB[LR])
    for i in order:
        print(f"{tasks[i][:51]:<52}{tB[LR][i]:>8.4f}"
              + "".join(f"{tB[m][i] - tB[LR][i]:>+15.4f}" for m in models[1:]))


if __name__ == "__main__":
    main()
