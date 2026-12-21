"""Does the soft OR over sentences add to 619 + e5?  python3 or_test.py bge:0 [bge:1 nl_bge:0 new:0]"""
import glob
import sys

import numpy as np

from added_family import BASE, family, line, paired
from portfolios import score

def report(pool):
    enc, s = pool.split(":")
    R = {}
    for f in sorted(glob.glob(f"results/families_or/{enc}/*_s{s}.npz")):
        if ".tmp" in f:
            continue
        d, t = {}, f.split("/")[-1][:-len(f"_s{s}.npz")]
        has_e5 = False
        for q in ("families", "families_joint", "families_enc2", "families_or"):
            try:
                with np.load(f"results/{q}/{enc}/{t}_s{s}.npz") as z:
                    if q == "families_enc2":
                        has_e5 = "j_e5" in z["names"]
                    d |= {k: z[k] for k in z.files if k != "names"}
            except FileNotFoundError:
                assert q in ("families_joint", "families_enc2") and enc != "bge", (q, t)
        for c, o in (("jc", "joint"), ("rc", "ricci")):
            if f"P_{c}" not in d and f"P_{o}" in d:     # neither: a task with one class
                d |= {f"P_{c}": d[f"P_{o}"], f"ll_{c}": d[f"ll_{o}"]}
        mix = lambda *v: score(d, {k: 1 / (5 + len(v)) for k in (*BASE, *v)})[0]
        r = R[t] = {"619": mix(), "619+so": mix("so"), "619+sw": mix("sw")}
        if has_e5:
            r |= {"619+e5": mix("j_e5"), "619+e5+so": mix("j_e5", "so"), "619+e5+sw": mix("j_e5", "sw")}

    print(f"\n{pool}: {len(R)} tasks")
    for base in ("619", "619+e5"):
        Q = {t: r for t, r in R.items() if base in r}
        if not Q:
            continue
        keys = (base, base + "+so", base + "+sw")
        print(f"{len(Q)}/{len(R)} tasks", {k: round(float(np.mean([r[k] for r in Q.values()])), 4) for k in keys})
        for v in ("so", "sw"):
            line(f"{base}+{v} − {base}", paired(Q, f"{base}+{v}", base))
            if any("Diversity" not in t for t in Q):
                line("    without Diversity", paired(Q, f"{base}+{v}", base, lambda t: "Diversity" not in t))
        for g in sorted({family(t) for t in Q}):
            q = [t for t in Q if family(t) == g]
            so, sw = (np.mean([Q[t][k] - Q[t][base] for t in q]) for k in keys[1:])
            print(f"    {g[:44]:44s}{len(q):3d}  so {so:+.4f}  sw {sw:+.4f}")


if __name__ == "__main__":
    for pool in sys.argv[1:]:
        report(pool)
