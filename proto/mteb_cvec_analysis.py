"""What do the 16 shared level weights c look like across MTEB tasks?
(the vectors from mteb_cvec.py: results/sslr/cvec_<encoder>.json)

  1. Shape: where the positive weight sits (peak level, centroid in log τ),
     how much negative weight there is and where, how many levels are used.
  2. A dictionary: non-negative matrix factorization of [c⁺, c⁻] (32 columns)
     with k atoms, and how much of the vectors k atoms reconstruct.
  3. Does the chosen temperature follow the task's distance scale? The
     centroid of the positive weight against neighbour-distance statistics of
     the stored points (d = 2 − 2 cos: nearest, 10th nearest, their gap).
  4. Stability: the peak across the 4 BGE splits, and BGE against MiniLM.
  Figures: results/figures/cvec_<encoder>.png, cvec_profiles.png

    python3 mteb_cvec_analysis.py > results/results_sslr_mteb_cvec.txt
"""
import json
import pathlib
from collections import Counter

import numpy as np
from scipy import stats

import sslr

HERE = pathlib.Path(__file__).parent
FIG = HERE / "results" / "figures"
LT = np.log2(sslr.LADDER)
NEG, POS, MID = "#257de0", "#ec4647", "#efefef"     # diverging pair (blue −, red +), gray midpoint


def load(enc):
    return json.load(open(HERE / "results" / "sslr" / f"cvec_{enc}.json"))


def dist_stats(task, enc, split):
    import argparse
    args = argparse.Namespace(data="mteb", name=task if enc == "bge" else f"{enc}/{task}",
                              split=split, runs=1)
    xs = next(sslr.splits(args))[0]
    g = xs @ xs.T
    np.fill_diagonal(g, -np.inf)
    s = -np.sort(-g, axis=1)
    d1, d10 = np.median(2 - 2 * s[:, 0]), np.median(2 - 2 * s[:, 9])
    dall = np.median(2 - 2 * g[np.triu_indices(len(g), 1)])
    return d1, d10, d10 - d1, dall


def shape(c):
    p, n = np.clip(c, 0, None), np.clip(-c, 0, None)
    cen = (p * np.arange(16)).sum() / p.sum()
    ncen = (n * np.arange(16)).sum() / n.sum() if n.sum() > 1e-9 else np.nan
    return dict(peak=int(np.argmax(c)), cen=cen, pos=p.sum(), neg=n.sum(), ncen=ncen,
                used=int((np.abs(c) > 0.02).sum()), npos=int((c > 0.02).sum()))


def fig_heatmap(rows, enc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    C = np.array([r["c"] for r in rows])
    order = np.lexsort((-C.max(1), [shape(c)["cen"] for c in C]))
    cmap = LinearSegmentedColormap.from_list("div", [NEG, MID, POS])
    fig, ax = plt.subplots(figsize=(7.5, 0.11 * len(rows) + 1.6))
    im = ax.imshow(C[order], aspect="auto", cmap=cmap,
                   norm=TwoSlopeNorm(0, vmin=-1.0, vmax=3.0), interpolation="nearest")
    ax.set_xticks(range(16), [f"{t:.3g}" for t in sslr.LADDER], rotation=60, fontsize=7)
    ax.set_xlabel("level temperature τ (d = 2 − 2 cos)")
    ax.set_yticks(range(len(rows)), [rows[i]["task"].replace("LegalBenchClassification", "LB")
                                     .replace("Classification", "")[:34] for i in order], fontsize=4.5)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.4, pad=0.02)
    cb.set_label("weight c (clipped at −1 and 3)", fontsize=8)
    ax.set_title(f"Shared level weights c, {enc}, split 0 ({len(rows)} tasks, sorted by centroid)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_profiles(sets, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (enc, rows) in zip(axes, sets):
        C = np.array([r["c"] for r in rows])
        q = np.percentile(C, [10, 50, 90], axis=0)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.fill_between(range(16), q[0], q[2], color="#257de0", alpha=0.15, lw=0)
        ax.plot(range(16), C.mean(0), color="#257de0", lw=2, label="mean")
        ax.plot(range(16), q[1], color="#f47230", lw=2, label="median")
        ax.set_xticks(range(0, 16, 2), [f"{t:.2g}" for t in sslr.LADDER[::2]], fontsize=7)
        ax.set_xlabel("τ")
        ax.set_title(f"{enc}: mean, median, 10–90 % band", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("weight c")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def nmf_report(C, label):
    from sklearn.decomposition import NMF
    X = np.concatenate([np.clip(C, 0, None), np.clip(-C, 0, None)], 1)
    print(f"\n  NMF dictionary of [c⁺, c⁻], {label}: share of ‖c‖² reconstructed")
    for k in (1, 2, 3, 4, 6, 8):
        m = NMF(k, init="nndsvda", max_iter=2000, random_state=0)
        W = m.fit_transform(X)
        R = W @ m.components_
        Rc = R[:, :16] - R[:, 16:]
        print(f"    k = {k}: {1 - ((C - Rc) ** 2).sum() / (C ** 2).sum():.3f}")
    m = NMF(4, init="nndsvda", max_iter=2000, random_state=0)
    W = m.fit_transform(X)
    print(f"  the 4 atoms (c⁺ − c⁻ per level, scaled to max |·| = 1; usage = share of tasks "
          f"with weight > 10 % of their max)")
    for i, a in sorted(enumerate(m.components_), key=lambda ia: (ia[1][:16] * np.arange(16)).sum()
                       / max(ia[1][:16].sum(), 1e-9)):
        v = a[:16] - a[16:]
        v = v / np.abs(v).max()
        use = (W[:, i] > 0.1 * W.max(1)).mean()
        print(f"    atom (usage {100 * use:3.0f} %): " + " ".join(f"{x:+.2f}" for x in v))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = {e: load(e) for e in ("bge", "minilm")}
    sets = [(e, [r for r in data[e] if r["split"] == 0]) for e in ("bge", "minilm")]
    for enc, rows in sets:
        fig_heatmap(rows, enc, FIG / f"cvec_{enc}.png")
    fig_profiles(sets, FIG / "cvec_profiles.png")

    print("Shared level weights c of LR + 16 levels (--low-c sweep), refitted at the chosen setting\n")
    for enc, rows in sets:
        C = np.array([r["c"] for r in rows])
        sh = [shape(c) for c in C]
        sd = np.array([abs(r["size_refit"] - r["size_dump"]) for r in rows])
        print(f"{enc}, split 0, {len(rows)} tasks (refit Σ|c| within 0.1 of the sweep's on "
              f"{(sd < 0.1).sum()}; the size term is not convex)")
        print("  peak level:   " + " ".join(f"{j}:{n}" for j, n in sorted(Counter(s['peak'] for s in sh).items())))
        print(f"  peak τ:       median {sslr.LADDER[int(np.median([s['peak'] for s in sh]))]:.3g}")
        print(f"  positive levels (> 0.02): " + " ".join(f"{j}:{n}" for j, n in
                                                      sorted(Counter(s['npos'] for s in sh).items())))
        print(f"  positive mass median {np.median([s['pos'] for s in sh]):.2f}, negative mass median "
              f"{np.median([s['neg'] for s in sh]):.2f}; negative mass > 0.05 on "
              f"{sum(s['neg'] > 0.05 for s in sh)} tasks")
        nc = np.array([s["ncen"] for s in sh if s["neg"] > 0.05])
        pc = np.array([s["cen"] for s in sh if s["neg"] > 0.05])
        print(f"  where the negative mass sits: centroid level median {np.median(nc):.1f}; colder than "
              f"the positive centroid on {(nc < pc).sum()}/{len(nc)}")
        print("  mean c per level: " + " ".join(f"{x:+.2f}" for x in C.mean(0)))
        nmf_report(C, enc)

    print("\nDoes the temperature follow the distance scale? (split 0; Spearman ρ of the positive "
          "centroid, in levels, i.e. log₂ τ × 2)")
    allr = []
    for enc, rows in sets:
        ds = np.array([dist_stats(r["task"], enc, 0) for r in rows])
        cen = np.array([shape(np.array(r["c"]))["cen"] for r in rows])
        for j, nm in enumerate(("d₁ (nearest)", "d₁₀ (10th nearest)", "d₁₀ − d₁", "median pair d")):
            r = stats.spearmanr(np.log2(ds[:, j]), cen)
            print(f"  {enc:<7}{nm:<20} median {np.median(ds[:, j]):.3f}   ρ = {r.statistic:+.2f} (p = {r.pvalue:.2g})")
        lt = LT[0] + cen / 2
        for j, nm in ((0, "d₁"), (2, "d₁₀ − d₁")):
            ratio = 2 ** lt / ds[:, j]
            print(f"  {enc:<7}τ_centroid / {nm:<10} median {np.median(ratio):.3f}, "
                  f"IQR {np.percentile(ratio, 25):.3f} – {np.percentile(ratio, 75):.3f}")
        allr.append((enc, rows, ds, cen))
    (_, rb, db, cb), (_, rm, dm, cm) = allr
    ib = {r["task"]: i for i, r in enumerate(rb)}
    pair = [(ib[r["task"]], i) for i, r in enumerate(rm) if r["task"] in ib]
    x, y = np.array([cb[i] for i, _ in pair]), np.array([cm[j] for _, j in pair])
    r = stats.spearmanr(x, y)
    print(f"\n  BGE against MiniLM, same task: centroid ρ = {r.statistic:+.2f}; MiniLM sits "
          f"{np.median(y - x):+.1f} levels from BGE (median); d₁ ratio MiniLM/BGE median "
          f"{np.median([dm[j, 0] / db[i, 0] for i, j in pair]):.2f}")

    print("\nStability across the 4 BGE splits")
    by = {}
    for r in data["bge"]:
        by.setdefault(r["task"], []).append(shape(np.array(r["c"]))["cen"])
    sp = np.array([np.std(v) for v in by.values() if len(v) == 4])
    print(f"  centroid level: std across splits median {np.median(sp):.2f} levels "
          f"(between tasks: {np.std([np.mean(v) for v in by.values()]):.2f})")


if __name__ == "__main__":
    main()
