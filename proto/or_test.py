"""Does the soft OR over sentences add to 619 + e5?  python3 or_test.py bge:0 [bge:1 nl_bge:0 new:0]"""
import glob
import sys

import numpy as np

from added_family import BASE, family, line, paired
from portfolios import score

for pool in sys.argv[1:]:
    enc, s = pool.split(":")
    R = {}
    for f in sorted(glob.glob(f"results/families_or/{enc}/*_s{s}.npz")):
        if ".tmp" in f:
            continue
        d, t = {}, f.split("/")[-1][:-len("_s0.npz")]
        for q in ("families", "families_joint", "families_enc2", "families_or"):
            try:
                with np.load(f"results/{q}/{enc}/{t}_s{s}.npz") as z:
                    d |= {k: z[k] for k in z.files if k != "names"}
            except FileNotFoundError:
                assert q in ("families_joint", "families_enc2") and enc != "bge", (q, t)
        for c, o in (("jc", "joint"), ("rc", "ricci")):
            if f"P_{c}" not in d:
                d |= {f"P_{c}": d[f"P_{o}"], f"ll_{c}": d[f"ll_{o}"]}
        mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
        r = R[t] = {"619": mix(), "619+so": mix("so"), "619+sw": mix("sw")}
        if "P_j_e5" in d:
            r |= {"619+e5": mix("j_e5"), "619+e5+so": mix("j_e5", "so"), "619+e5+sw": mix("j_e5", "sw")}
    print(f"\n{pool}: {len(R)} tasks", {k: round(float(np.mean([r[k] for r in R.values()])), 4) for k in next(iter(R.values()))})
    for base in ("619+e5", "619"):
        if base not in next(iter(R.values())):
            continue
        for v in ("so", "sw"):
            line(f"{base}+{v} − {base}", paired(R, f"{base}+{v}", base))
            line("    without Diversity", paired(R, f"{base}+{v}", base, lambda t: "Diversity" not in t))
    top = "619+e5" if "619+e5" in next(iter(R.values())) else "619"
    for g in sorted({family(t) for t in R}):
        q = [t for t in R if family(t) == g]
        print(f"    {g[:44]:44s}{len(q):3d}  so {np.mean([R[t][top + '+so'] - R[t][top] for t in q]):+.4f}  sw {np.mean([R[t][top + '+sw'] - R[t][top] for t in q]):+.4f}")
