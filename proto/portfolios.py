"""Score portfolios of model families from the predictions stored by family_dump.py.

    python3 portfolios.py                       # every pool with results
    python3 portfolios.py bge:1 --pairs 617:615,618:617
    python3 portfolios.py bge:0 --check         # against the stored runs of the same ideas

A portfolio is {family: prior}; its weights are softmax(log-evidence + log prior), the
log-evidence being the family's out-of-fold one, so test labels are used for scoring only.
Δ is in bits per test row (negative = better), ± the standard error clustered by task family."""
import argparse
import collections
import json
import math
import pathlib

import numpy as np

from ideas_summary import family, sign_p

HERE = pathlib.Path(__file__).parent
DUMPS = HERE / "results" / "families"
E15 = {"LR": 0.25, "lda": 0.125, "tot": 0.125}
PORTFOLIOS = {
    "7210": {"LR": 1.0},
    "6050": {"dense": 0.5, "LR": 0.5},
    "615": {"dense": 0.25, "LR": 0.25, "lda": 0.25, "tot": 0.25},
    "6153": {"dense": 1 / 6, "q85": 1 / 6, "ricci": 1 / 6, **E15},
    "6154": {"dense": .1, "q85": .1, "ricci": .1, "cl1": .1, "tweedie": .1, **E15},
    "616": {"dense": .125, "q85": .125, "char95": .25, **E15},
    "617": {"dense": .1, "q85": .1, "ricci": .1, "LR": .25, "char95": .25, "lda": .1, "tot": .1},
    # Half the prior on embedding-only families, half on families that read the text; fixed
    # before any result of the new families was seen.
    "618": {"LR": 1 / 6, "dense": 1 / 18, "q85": 1 / 18, "ricci": 1 / 18, "lda": 1 / 12, "tot": 1 / 12,
            "char95": .125, "word": .125, "lexlr": .125, "joint": .125},
    # Simplified 618, chosen by ablation on bge:1 (so bge:1 flatters it); fixed on 2026-12-19
    # before any MiniLM result of a text family was seen: minilm:0 is its test.
    "619": {"joint": .2, "ricci": .2, "LR": .2, "lexlr": .2, "tot": .2},
    # Families of family_dump.py --set joint. Chosen on bge:0 + minilm:0 (lowest mean of the
    # candidates in research/idea_notes.md); bge:1 is its confirmation.
    "624": {"jr": 1 / 3, "lexlr": 1 / 3, **{b: 1 / 15 for b in ("jb25", "jb50", "jc", "jb200", "jb400")}},
    "619c": {"jc": .2, "rc": .2, "LR": .2, "lexlr": .2, "tot": .2},
    "joint": {"joint": 1.0},
    "lexlr": {"lexlr": 1.0},
}


def extended(base, *extra):
    names = (*PORTFOLIOS[base], *extra)
    return dict.fromkeys(names, 1 / len(names))


for base in ("619", "619c"):
    PORTFOLIOS[base + "+e5"] = extended(base, "j_e5")
    PORTFOLIOS[base + "+e5+mpnet"] = extended(base, "j_e5", "j_mpnet")


def load(enc, split):
    out = {}
    for f in sorted((DUMPS / enc).glob(f"*_s{split}.npz")):
        if not f.name.endswith(".tmp.npz"):
            with np.load(f) as d:
                a = {k: d[k] for k in d.files}
            for group in ("families_joint", "families_enc2", "families_mpnet"):
                g = HERE / "results" / group / enc / f.name
                if not g.exists():
                    continue
                with np.load(g) as d:
                    for key in ("K", "N", "y_test"):
                        if not np.array_equal(d[key], a[key]):
                            raise ValueError(f"Inconsistent {key} in {g}")
                    extra = {k: d[k] for k in d.files if k.startswith(("ll_", "P_", "sec_"))}
                    dup = sorted(k for k in extra if k in a)
                    if dup:
                        raise ValueError(f"Duplicate {dup} in {g} and an earlier dump")
                    a.update(extra)
            out[f.name[:-len(f"_s{split}.npz")]] = a
    return out


def logsumexp(v):
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        raise ValueError("logsumexp: empty input")
    m = v.max()
    return m + math.log(np.exp(v - m).sum())


def score(d, pri):
    """(test bits, accuracy, {family: weight}) of one portfolio on one task."""
    if int(d["K"]) < 2:
        return 0.0, 1.0, {}
    missing = [n for n in pri if f"ll_{n}" not in d or f"P_{n}" not in d]
    if missing:
        raise ValueError(f"score: task is missing families {missing}")
    if any(not (p > 0) for p in pri.values()):
        raise ValueError(f"score: portfolio priors must be positive, got {pri}")
    lp = np.array([logsumexp(d[f"ll_{n}"]) - math.log(len(d[f"ll_{n}"])) + math.log(p) for n, p in pri.items()])
    w = np.exp(lp - logsumexp(lp))
    P = sum(wi * d[f"P_{n}"].astype(float) for wi, n in zip(w, pri))
    y = d["y_test"]
    return (float(-np.log2(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()),
            float((P.argmax(1) == y).mean()), dict(zip(pri, w)))


def paired(a, b, verbose=True):
    """a, b: {task: bits}. Prints Δ = a − b with its clustered standard error."""
    ts = sorted(set(a) & set(b))
    d = np.array([a[t] - b[t] for t in ts])
    fam = collections.defaultdict(list)
    for t, x in zip(ts, d):
        fam[t if t.startswith("NL_") else family(t)].append(x)
    n, m, G = len(d), d.mean(), len(fam)
    se = float("nan") if G < 2 else math.sqrt(G / (G - 1) * sum((sum(v) - len(v) * m) ** 2 for v in fam.values())) / n
    wins, nz = int((d < -1e-6).sum()), int((np.abs(d) > 1e-6).sum())
    s = (f"{m:+.4f} ± {se:.4f}  macro {np.mean([np.mean(v) for v in fam.values()]):+.4f}  "
         f"better {wins}/{nz}  p={sign_p(wins, nz):.2g}")
    if verbose:
        s += "\n      " + "; ".join(f"{f.replace('legal: ', '').replace('topic: ', '')} {np.mean(v):+.4f} "
                                    f"{sum(x < -1e-6 for x in v)}/{len(v)}"
                                    for f, v in sorted(fam.items(), key=lambda kv: np.mean(kv[1])))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="*")
    ap.add_argument("--pairs", default="615:7210,6153:615,616:615,617:615,617:616,617:6153,6154:6153,618:617,619:618,619:617,624:619,619c:619,joint:617,lexlr:7210,619c+e5+mpnet:619c+e5,619+e5+mpnet:619+e5")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--save", action="store_true", help="write results/families/portfolios_<enc>_s<split>.json")
    args = ap.parse_args()
    pools = args.pools or sorted({f"{p.parent.name}:{p.stem.rsplit('_s', 1)[1]}" for p in DUMPS.glob("*/*_s?.npz")})
    for pool in pools:
        enc, split = pool.split(":")
        D = load(enc, split)
        if not D:
            print(f"\n== {pool}: no results")
            continue
        have = {i: pri for i, pri in PORTFOLIOS.items()                # families fitted on every task
                if all(f"P_{n}" in d for d in D.values() if int(d["K"]) >= 2 for n in pri)}
        S = {i: {t: score(d, pri) for t, d in D.items()} for i, pri in have.items()}
        bits = {i: {t: v[0] for t, v in s.items()} for i, s in S.items()}
        print(f"\n== {pool}: {len(D)} tasks")
        for i in have:
            w = collections.Counter()
            for v in S[i].values():
                w.update(v[2])
            print(f"  {i:6s} {np.mean(list(bits[i].values())):.4f} bits  {100 * np.mean([v[1] for v in S[i].values()]):.2f} %  "
                  + " ".join(f"{k}:{x / len(D):.2f}" for k, x in w.most_common()))
        for p in args.pairs.split(","):
            a, b = p.split(":")
            if a not in have or b not in have:
                continue
            print(f"  {a} vs {b}: {paired(bits[a], bits[b])}")
        if args.check:
            for i in have:
                e = []
                for t in D:
                    f = HERE / f"results/ideas/{i}/{enc}__{t}_s{split}.json"
                    if f.exists():
                        e.append((abs(json.load(open(f))["bits"] - bits[i][t]), t))
                if e:
                    print(f"  check {i}: {len(e)} tasks, max |Δbits| {max(e)[0]:.1e} ({max(e)[1]})")
        if args.save:
            json.dump({i: {t: [round(v[0], 6), round(v[1], 5)] for t, v in s.items()} for i, s in S.items()},
                      open(DUMPS / f"portfolios_{enc}_s{split}.json", "w"), indent=0)


if __name__ == "__main__":
    main()
