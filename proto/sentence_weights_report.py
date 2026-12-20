"""Tables of sentence_weights.py: optimal first/last weights (held-out by family), question weights."""
import glob
import json
import math
import sys

import numpy as np

from ideas_summary import family
from sentence_weights import BETAS, GRID, OUT

sp = sys.argv[1] if len(sys.argv) > 1 else "0"
R = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / f"*_s{sp}.json")))]
fam = np.array([family(r["task"]) for r in R])


def se(x, g):                                          # clustered by task family
    u = [(x[g == f] - x.mean()).sum() for f in set(g)]
    return math.sqrt(sum(v * v for v in u)) / len(x)


def show(name, x, g):
    print(f"  {name:46s}{x.mean():+.4f} ± {se(x, g):.4f}  better {int((x < -1e-6).sum())}/{len(x)}")


three = np.array([r["three"] for r in R])
print(len(R), "tasks; largest residual", max(v[3] for r in R for v in r["res"].values()))
for title, keep in (("all", three >= 0), ("≥ 20 % of texts with a paragraph of 3+ sentences", three >= 0.2)):
    Q, g = [r for r, k in zip(R, keep) if k], fam[keep]
    col = lambda c, i: np.array([r["res"][c][i] for r in Q])
    print(f"\n{title}: {len(Q)} tasks; whole text {col('full', 1).mean():.4f} test bits")
    for m, what in (("p", "per paragraph"), ("t", "whole text as one paragraph")):
        names = [f"{m}_{a}_{b}" for a in GRID for b in GRID]
        cv, te = (np.stack([col(c, i) for c in names]) for i in (0, 1))
        eq = names.index(f"{m}_1_1")
        print(f" {what}: mean CV bits − equal weights; rows = first × {GRID}, columns = last")
        for i, a in enumerate(GRID):
            print(f"  {a:4}", " ".join(f"{v:+.4f}" for v in (cv[i * 6:i * 6 + 6] - cv[eq]).mean(1)))
        best = cv.mean(1).argmin()
        held = np.array([cv[:, g != f].mean(1).argmin() for f in g])
        own, n = cv.argmin(0), np.arange(len(Q))
        print(f"  best for all by CV: {names[best]}; chosen without the family: { {names[h]: int((held == h).sum()) for h in set(held)} }")
        show("test: equal − whole text", te[eq] - col("full", 1), g)
        show("test: one setting, family held out − equal", te[held, n] - te[eq], g)
        show("test: own setting per task by CV − equal", te[own, n] - te[eq], g)
        ma, mb = (np.median([GRID[o // 6] for o in own]), np.median([GRID[o % 6] for o in own]))
        print(f"  median of the own settings: first × {ma}, last × {mb}")
for f in sorted(set(fam)):
    q = [r for r, h in zip(R, fam) if h == f]
    d = {c: np.mean([r["res"][c][0] - r["res"]["p_1_1"][0] for r in q]) for c in R[0]["res"] if c[0] == "p"}
    b = min(d, key=d.get)
    print(f"{f:28s}{len(q):3d} whole {np.mean([r['res']['full'][1] for r in q]):.4f} equal {np.mean([r['res']['p_1_1'][1] for r in q]):.4f} "
          f"best {b:9s}{np.mean([r['res'][b][1] for r in q]):.4f} (test)")
print("\nquestion weighting, test bits (β by CV per task: 'cv')")
for k in ("qi", "qd", "qx"):
    q = [(r, f) for r, f in zip(R, fam) if f"{k}_{BETAS[0]}" in r["res"]]
    if not q:
        continue
    g = np.array([f for _, f in q])
    pick = lambda r: min((r["res"][f"{k}_{b}"] for b in BETAS), key=lambda v: v[0])[1]
    print(k, len(q), "tasks")
    for b in BETAS:
        show(f"β = {b} − equal (t_1_1)", np.array([r["res"][f"{k}_{b}"][1] - r["res"]["t_1_1"][1] for r, _ in q]), g)
    show("β by CV − equal", np.array([pick(r) - r["res"]["t_1_1"][1] for r, _ in q]), g)
    show("β by CV − whole text", np.array([pick(r) - r["res"]["full"][1] for r, _ in q]), g)
    for f in sorted(set(g)):
        print(f"    {f:28s}{np.mean([pick(r) - r['res']['t_1_1'][1] for r, h in q if h == f]):+.4f}")
q = [(r, f) for r, f in zip(R, fam) if "qd_3" in r["res"]]
for b in BETAS:
    show(f"right − wrong question, β = {b}", np.array([r["res"][f"qd_{b}"][1] - r["res"][f"qx_{b}"][1] for r, _ in q]), np.array([f for _, f in q]))
