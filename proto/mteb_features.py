"""Which MTEB tasks does "LR + 16 levels, shared c" win on? Per-task features
against its test-bits difference to logistic regression.

Features come from the cached embeddings (cache/mteb/<task>.npz) and the
sslr.py dumps (results/sslr/mteb/<task>.json):
  n        stored (training) examples, before the validation split
  K        classes
  H        label entropy of the training set, bits
  minfrac  frequency of the rarest training class
  LRbits   LR test bits/label;  LRrel = LRbits / H  (share of uncertainty left)
  LRacc    LR test accuracy
  knn      10-NN cosine test accuracy minus LR test accuracy (local structure)
  knn1     1-NN test accuracy minus LR test accuracy
  nnsim    mean cosine similarity of a test point to its nearest stored point
  dup      share of test points with a stored neighbour at cosine ≥ 0.98
  aniso    mean pairwise cosine similarity of stored points
  effdim   participation ratio of the stored-point covariance spectrum
  n/K      examples per class
  legal    LegalBench task

    python3 mteb_features.py > results/results_sslr_mteb_features.txt
"""
import json
import pathlib

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).parent
DIR = HERE / "results" / "sslr" / "mteb"
CACHE = HERE / "cache" / "mteb"
LR, M16 = "logistic regression", "LR + 16 levels, shared c"


def features(t):
    d = np.load(CACHE / f"{t}.npz")
    xtr, ytr, xte, yte = d["xtr"], d["ytr"], d["xte"], d["yte"]
    xtr = xtr / np.linalg.norm(xtr, axis=1, keepdims=True)
    xte = xte / np.linalg.norm(xte, axis=1, keepdims=True)
    seen = np.isin(yte, ytr)
    xte, yte = xte[seen], yte[seen]
    cls, cnt = np.unique(ytr, return_counts=True)
    p = cnt / cnt.sum()
    s = xte @ xtr.T
    order = np.argsort(-s, axis=1)
    nn1 = ytr[order[:, 0]]
    top = ytr[order[:, :10]]
    knn = np.array([np.bincount(np.searchsorted(cls, r), minlength=len(cls)).argmax() for r in top])
    knn = cls[knn]
    g = xtr @ xtr.T
    iu = np.triu_indices(len(xtr), 1)
    ev = np.clip(np.linalg.eigvalsh(np.cov(xtr.T)), 0, None)
    return dict(n=len(xtr), K=len(cls), H=-(p * np.log2(p)).sum(), minfrac=p.min(),
                knnacc=(knn == yte).mean(), nn1acc=(nn1 == yte).mean(),
                nnsim=s.max(1).mean(), dup=(s.max(1) >= 0.98).mean(),
                aniso=g[iu].mean(), effdim=ev.sum() ** 2 / (ev ** 2).sum())


def main():
    rows = []
    for f in sorted(DIR.glob("*.json")):
        r = json.load(open(f))["res"]
        t = f.stem
        ft = features(t)
        lb, la = r[LR][0][0], r[LR][0][1]
        mb = r[M16][0][0]
        ft.update(task=t, legal=float("LegalBench" in t), LRbits=lb, LRacc=la,
                  LRrel=lb / max(ft["H"], 1e-9), knn=ft["knnacc"] - la, knn1=ft["nn1acc"] - la,
                  nK=ft["n"] / ft["K"], delta=mb - lb, rel=(mb - lb) / max(lb, 1e-9),
                  sumc=float(r[M16][0][2].split("Σ|c|=")[1].split()[0]))
        rows.append(ft)
    feats = ["n", "K", "nK", "H", "minfrac", "LRbits", "LRrel", "LRacc", "knn", "knn1",
             "nnsim", "dup", "aniso", "effdim", "legal", "sumc"]
    delta = np.array([r["delta"] for r in rows])
    rel = np.array([r["rel"] for r in rows])
    win = delta < 0
    print(f"{len(rows)} tasks, 16 levels shared better than LR on {win.sum()}\n")
    print(f"{'feature':<9}{'median win':>12}{'median lose':>13}{'MWU p':>9}"
          f"{'ρ(Δ)':>8}{'p':>9}{'ρ(rel)':>8}{'p':>9}")
    for k in feats:
        v = np.array([r[k] for r in rows])
        mw = stats.mannwhitneyu(v[win], v[~win]).pvalue
        r1 = stats.spearmanr(v, delta)
        r2 = stats.spearmanr(v, rel)
        print(f"{k:<9}{np.median(v[win]):>12.4g}{np.median(v[~win]):>13.4g}{mw:>9.2g}"
              f"{r1.statistic:>+8.2f}{r1.pvalue:>9.2g}{r2.statistic:>+8.2f}{r2.pvalue:>9.2g}")

    print("\nρ < 0: larger feature value goes with a larger gain (more negative Δ)\n")
    print(f"{'task':<50}{'Δ':>8}{'rel':>7}{'n':>6}{'K':>5}{'LRbits':>8}{'LRacc':>7}"
          f"{'knn':>7}{'nnsim':>7}{'dup':>6}{'Σ|c|':>6}")
    for r in sorted(rows, key=lambda r: r["delta"]):
        print(f"{r['task'][:49]:<50}{r['delta']:>+8.4f}{100 * r['rel']:>+6.1f}%{r['n']:>6}{r['K']:>5}"
              f"{r['LRbits']:>8.3f}{r['LRacc']:>7.3f}{r['knn']:>+7.3f}{r['nnsim']:>7.3f}"
              f"{r['dup']:>6.2f}{r['sumc']:>6.2f}")


if __name__ == "__main__":
    main()
