"""Ideas that only select or combine already fitted models, computed from idea 0's
cache (p(true label) on validation and test for every LR and reference candidate).
Writes results/ideas/<id>/<enc>__<task>_s0.json like ideas.py does.

    python3 ideas_cache.py 143 72 78 68 71 80
"""
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
RES = HERE / "results" / "ideas"
LN2 = math.log(2.0)


def nll(p):
    """Per-example code length in bits."""
    return -np.log2(np.clip(p, 1e-12, 1.0))


def best(v):
    """Index of the validation-best row of (G, n) probabilities."""
    return int(np.argmin(nll(v).mean(1)))


def hyper_ensemble(c):
    """143: average the k validation-best reference settings, k chosen on validation."""
    order = np.argsort(nll(c["ref_v"]).mean(1))
    out = []
    for k in (1, 2, 3, 5, 8, 13):
        pv, pt = c["ref_v"][order[:k]].mean(0), c["ref_t"][order[:k]].mean(0)
        out.append((nll(pv).mean(), nll(pt).mean(), f"k={k}"))
    return out


def two(c):
    """Validation-best LR and validation-best reference: (val, test) probabilities."""
    i, j = best(c["lr_v"]), best(c["ref_v"])
    return c["lr_v"][i], c["lr_t"][i], c["ref_v"][j], c["ref_t"][j]


def bma(c):
    """72: LR and the reference weighted by their validation likelihoods."""
    lv, lt, rv, rt = two(c)
    s = np.array([-nll(lv).sum(), -nll(rv).sum()]) * LN2
    w = np.exp(s - s.max()); w /= w.sum()
    return [(nll(w[0] * lv + w[1] * rv).mean(), nll(w[0] * lt + w[1] * rt).mean(), f"w_ref={w[1]:.3g}")]


def half(c):
    """78: a 50/50 average of LR and the reference."""
    lv, lt, rv, rt = two(c)
    return [(nll((lv + rv) / 2).mean(), nll((lt + rt) / 2).mean(), "50/50")]


def mixture(c):
    """68 (mixture arm): (1 − α) LR + α reference, α on validation."""
    lv, lt, rv, rt = two(c)
    return [(nll((1 - a) * lv + a * rv).mean(), nll((1 - a) * lt + a * rt).mean(), f"α={a:g}")
            for a in np.linspace(0, 1, 21)]


def one_se(c):
    """71: the reference only if it beats LR on validation by more than one standard error."""
    lv, lt, rv, rt = two(c)
    d = nll(rv) - nll(lv)
    use = d.mean() < -d.std() / math.sqrt(len(d))
    return [(0.0, nll(rt if use else lt).mean(), "reference" if use else "LR")]


def risk_averse(c):
    """80: choose between LR and the reference with validation losses counted twice."""
    lv, lt, rv, rt = two(c)
    d = nll(rv) - nll(lv)
    use = np.where(d > 0, 2 * d, d).mean() < 0
    return [(0.0, nll(rt if use else lt).mean(), "reference" if use else "LR")]


IDEAS = {143: hyper_ensemble, 72: bma, 78: half, 68: mixture, 71: one_se, 80: risk_averse}


def main():
    for i in map(int, sys.argv[1:]):
        out = RES / str(i)
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((RES / "0").glob("*.npz")):
            c = dict(np.load(f))
            vb, tb, tag = min(IDEAS[i](c), key=lambda r: r[0])
            json.dump({"idea": i, "bits": float(tb), "acc": None, "tag": tag, "val_bits": float(vb)},
                      open(out / (f.stem + ".json"), "w"))
        print(i, len(list(out.glob("*.json"))))


if __name__ == "__main__":
    main()
