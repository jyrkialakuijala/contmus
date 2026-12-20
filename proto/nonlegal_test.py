"""619 on the held-out non-legal tasks (plan in idea_notes.md).  python3 nonlegal_test.py bge minilm"""
import math
import sys

import numpy as np

from portfolios import PORTFOLIOS, score

for enc in sys.argv[1:]:
    names = open(f"cache/mteb/nl_{enc}/tasks.txt").read().split()
    R = {}
    for t in names:
        with np.load(f"results/families/nl_{enc}/{t}_s0.npz") as z:
            d = {k: z[k] for k in z.files if k != "names"}
        R[t] = {p: score(d, PORTFOLIOS[p])[0] for p in ("7210", "615", "617", "619")} | {"K": int(d["K"]), "N": int(d["N"])}
    m = {p: np.mean([r[p] for r in R.values()]) for p in ("7210", "615", "617", "619")}
    print(f"\n{enc}: {len(R)} tasks, bits", {p: round(float(v), 4) for p, v in m.items()})
    for b in ("617", "615", "7210"):
        x = np.array([r["619"] - r[b] for r in R.values()])
        up = int((x < -1e-6).sum())
        p = min(1.0, 2 * sum(math.comb(len(x), k) for k in range(max(up, len(x) - up), len(x) + 1)) / 2 ** len(x))
        print(f"  619 − {b}: {x.mean():+.4f} ± {x.std(ddof=1) / math.sqrt(len(x)):.4f}, better {up}/{len(x)}, median {np.median(x):+.4f}, sign test p = {p:.2g}")
    for t, r in sorted(R.items(), key=lambda q: q[1]["619"] - q[1]["617"]):
        print(f"    {t[3:]:44s} K={r['K']:<3d} 7210 {r['7210']:.4f}  617 {r['617']:.4f}  619 {r['619']:.4f}  {r['619'] - r['617']:+.4f}")
