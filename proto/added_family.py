"""Which family of a --set run should join 619c?  Uniform prior over the six families.

    python3 added_family.py enc2 0 1        choose on split 0, confirm on split 1
"""
import glob
import math
import os
import sys

import numpy as np

from ideas_summary import family as task_family
from portfolios import PORTFOLIOS, score


def family(t):
    """Task family; every non-legal held-out task is its own, a fresh task belongs to its source,
    a multilingual one (ML<dataset>_<language>) to its dataset."""
    if t.startswith("ML") and t[-3:-2] == "_":
        return t[:-3]
    if t.startswith("FR_"):
        from prep_fresh import SOURCES
        return SOURCES[t[3:]][0]
    return t if t.startswith("NL_") else task_family(t)


BASE = PORTFOLIOS["619c"]


def table(kind, split, enc="bge"):
    """{task: {name: test bits}}: 619c, 617, jc, every new family alone (v) and added to 619c (+v)."""
    R = {}
    for f in sorted(glob.glob(f"results/families_{kind}/{enc}/*_s{split}.npz")):
        if "tmp" in f:
            continue
        t, d = f.split("/")[-1][:-len("_s0.npz")], {}
        for q in ("families", "families_joint", f"families_{kind}"):
            if q == "families_joint" and not os.path.exists(f"results/{q}/{enc}/{t}_s{split}.npz"):
                continue                               # held-out pools: `joint` and `ricci` instead of jc, rc
            with np.load(f"results/{q}/{enc}/{t}_s{split}.npz") as z:
                d |= {k: z[k] for k in z.files if k != "names"}
                new = [str(n) for n in z["names"]]
        for c, o in (("jc", "joint"), ("rc", "ricci")):
            if f"P_{c}" not in d and f"P_{o}" in d:     # neither: a task with one class
                d |= {f"P_{c}": d[f"P_{o}"], f"ll_{c}": d[f"ll_{o}"]}
        r = {"619c": score(d, BASE)[0], "jc": score(d, {"jc": 1.0})[0], "617": score(d, PORTFOLIOS["617"])[0]}
        for v in new:
            r[v] = score(d, {v: 1.0})[0]
            r["+" + v] = score(d, {**{k: 1 / 6 for k in BASE}, v: 1 / 6})[0]
        R[t] = r
    return R


def paired(R, a, b, keep=None):
    """Mean difference a − b, standard error clustered by family, tasks better, two-sided sign test."""
    T = [t for t in R if keep is None or keep(t)]
    x, g = np.array([R[t][a] - R[t][b] for t in T]), np.array([family(t) for t in T])
    se = float("nan") if len(set(g)) < 2 else math.sqrt(sum((x[g == f] - x.mean()).sum() ** 2 for f in set(g))) / len(x)
    up, n = int((x < -1e-6).sum()), int((abs(x) > 1e-6).sum())
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(max(up, n - up), n + 1)) / 2 ** n)
    return x.mean(), se, up, len(x), p


def line(name, q):
    print(f"{name:34s}{q[0]:+.4f} ± {q[1]:.4f}  better {q[2]}/{q[3]}  sign test p = {q[4]:.2g}")


if __name__ == "__main__":
    kind, specs = sys.argv[1], sys.argv[2:]
    parse = lambda s: (s.split(":")[0], s.split(":")[1]) if ":" in s else ("bge", s)
    enc0, s0 = parse(specs[0])
    R = table(kind, s0, enc0)
    common = set.intersection(*(set(r) for r in R.values()))
    new = [k[1:] for k in next(iter(R.values())) if k[0] == "+" and k in common]
    m = lambda k, R=R: np.mean([r[k] for r in R.values()])
    print(f"{kind}, {enc0}:{s0}: {len(R)} tasks; 617 {m('617'):.4f}, 619c {m('619c'):.4f}, jc {m('jc'):.4f}")
    for v in sorted(new, key=lambda v: m("+" + v)):
        print(f"  {v:12s} alone {m(v):.4f}  619c+{v} {m('+' + v):.4f}", end="  ")
        line("", paired(R, "+" + v, "619c"))
    pool = [v for v in new if v != "j_all" and v[0] != "o"] if kind == "enc2" else new
    best = min(pool, key=lambda v: m("+" + v))
    print(f"chosen: 619c+{best}")
    for sp in specs:
        enc, s = parse(sp)
        Q = table(kind, s, enc)
        print(f"{enc}:{s}: 619c {m('619c', Q):.4f}, 619c+{best} {m('+' + best, Q):.4f}")
        line(f"  619c+{best} − 619c", paired(Q, "+" + best, "619c"))
        line("    without Diversity", paired(Q, "+" + best, "619c", lambda t: family(t) != "legal: Diversity"))
        for f in sorted({family(t) for t in Q}):
            line("    " + f, paired(Q, "+" + best, "619c", lambda t: family(t) == f))
        if kind == "enc2":
            if "+j_all" in next(iter(Q.values())):
                line("  619c+j_all − 619c", paired(Q, "+j_all", "619c"))
            if "+o" + best[1:] in next(iter(Q.values())):
                line(f"  619c+{best} − 619c+o{best[1:]}", paired(Q, "+" + best, "+o" + best[1:]))
