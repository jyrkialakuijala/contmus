"""Creative Experiment A: Tempered and log-linear (Product-of-Experts) cross-family pooling.
Plan in research/idea_notes.md.

    ../.venv/bin/python meta_pool.py bge:0                     # select on dev split 0
    ../.venv/bin/python meta_pool.py --confirm MODE BETA bge:1 nl_bge:0 new:0
"""
import argparse
import math

import numpy as np

from added_family import family, line, paired
from portfolios import PORTFOLIOS, load, logsumexp

BETAS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0)


def score_pool(d, pri, mode="lin", beta=1.0):
    if int(d["K"]) < 2:
        return 0.0
    ev = np.array([logsumexp(d[f"ll_{n}"]) - math.log(len(d[f"ll_{n}"])) for n in pri])
    lp = beta * ev + np.array([math.log(p) for p in pri.values()])
    w = np.exp(lp - logsumexp(lp))
    Ps = [np.clip(d[f"P_{n}"].astype(np.float64), 1e-12, 1.0) for n in pri]
    if mode == "lin":
        P = sum(wi * Pi for wi, Pi in zip(w, Ps))
    elif mode == "geo":
        logP = sum(wi * np.log(Pi) for wi, Pi in zip(w, Ps))
        logP -= logP.max(1, keepdims=True)
        P = np.exp(logP)
        P /= P.sum(1, keepdims=True)
    else:
        raise ValueError(mode)
    y = d["y_test"]
    return float(-np.log2(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean())


def eval_pool(pool, portfolio, modes=("lin", "geo"), betas=BETAS):
    enc, sp = pool.split(":")
    D = load(enc, sp)
    pri = PORTFOLIOS[portfolio]
    # Map jc/rc to joint/ricci on held-out pools
    R = {}
    for t, d in D.items():
        if int(d["K"]) < 2:
            R[t] = {f"{m}:{b}": 0.0 for m in modes for b in betas}
            continue
        dd = dict(d)
        for c, o in (("jc", "joint"), ("rc", "ricci")):
            if f"P_{c}" not in dd and f"P_{o}" in dd:
                dd |= {f"P_{c}": dd[f"P_{o}"], f"ll_{c}": dd[f"ll_{o}"]}
        if not all(f"P_{n}" in dd for n in pri):
            continue
        R[t] = {f"{m}:{b}": score_pool(dd, pri, m, b) for m in modes for b in betas}
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--confirm", nargs=2, metavar=("MODE", "BETA"))
    a = ap.parse_args()
    no = lambda t: family(t) != "legal: Diversity"

    if a.confirm:
        mode, beta = a.confirm[0], float(a.confirm[1])
        for pool in a.pools:
            for pf in ("619c+e5", "619c+e5+mpnet"):
                R = eval_pool(pool, pf, modes=("lin", mode), betas=(1.0, beta))
                if not R:
                    continue
                k_new, k_old = f"{mode}:{beta}", "lin:1.0"
                print(f"\n== {pool} | {pf} ({len(R)} tasks): std {np.mean([r[k_old] for r in R.values()]):.4f} "
                      f"-> {k_new} {np.mean([r[k_new] for r in R.values()]):.4f} ==")
                line(f"  {k_new} − std", paired(R, k_new, k_old))
                line("    without Diversity", paired(R, k_new, k_old, no))
        return

    pool = a.pools[0]
    for pf in ("619c+e5", "619c+e5+mpnet"):
        R = eval_pool(pool, pf)
        print(f"\n== {pool} | {pf} ({len(R)} tasks): standard lin:1.0 = {np.mean([r['lin:1.0'] for r in R.values()]):.4f} ==")
        best_k, best_m = "lin:1.0", np.mean([r["lin:1.0"] for t, r in R.items() if no(t)])
        for m in ("lin", "geo"):
            for b in BETAS:
                k = f"{m}:{b}"
                if k == "lin:1.0":
                    continue
                q_all = paired(R, k, "lin:1.0")
                q_no = paired(R, k, "lin:1.0", no)
                print(f"  {k:8s}  all {q_all[0]:+.4f} ± {q_all[1]:.4f} ({q_all[2]}/{q_all[3]})  "
                      f"noDiv {q_no[0]:+.4f} ± {q_no[1]:.4f} ({q_no[2]}/{q_no[3]}, p={q_no[4]:.2g})")
                mv = np.mean([r[k] for t, r in R.items() if no(t)])
                if mv < best_m:
                    best_m, best_k = mv, k
        print(f"  -> best noDiv on {pool}: {best_k}")


if __name__ == "__main__":
    main()
