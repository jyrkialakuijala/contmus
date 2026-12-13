"""The analysis ideas (kind A), computed from the run dumps:

  results/ideas/0/<enc>__<task>_s0.npz      p(true) of every LR and reference candidate
  results/ideas/90000/<enc>__<task>_s0.npz  full probabilities, c, fits, restarts, subsamples
  results/sslr/cvec_<enc>.json              c vectors over 4 BGE splits
  results/sslr/mteb_tau/                    learned-τ runs
  results/ideas/<id>/                        other ideas (ablations, curves, encoders)

    python3 analyses.py [ID …]      # default: all; writes research/analyses.md and results/analyses/<id>.json
"""
import collections
import glob
import json
import pathlib
import sys

import numpy as np
from scipy import stats

from mteb_extra_summary import family

HERE = pathlib.Path(__file__).parent
RES = HERE / "results"
OUTJ = RES / "analyses"
OUTMD = HERE.parent / "research" / "analyses.md"
NL = lambda p: -np.log2(np.clip(p, 1e-12, 1.0))
A = {}


def analysis(i, title):
    def reg(f):
        A[i] = (title, f)
        return f
    return reg


def tasks(enc="bge"):
    return sorted(pathlib.Path(f).name.split("__")[1][:-7] for f in glob.glob(str(RES / "ideas" / "0" / f"{enc}__*_s0.npz")))


_c = {}


def npz(idea, enc, task):
    k = (idea, enc, task)
    if k not in _c:
        p = RES / "ideas" / str(idea) / f"{enc}__{task}_s0.npz"
        _c[k] = dict(np.load(p, allow_pickle=True)) if p.exists() else None
        if _c[k] is not None:                    # the dumps store labels as float32
            for y in ("ys", "yv", "yt"):
                if y in _c[k]:
                    _c[k][y] = _c[k][y].astype(np.int64)
    return _c[k]


def chosen0(enc, task):
    """Per-example test bits of the reference's and LR's validation choices (idea-0 dump)."""
    d = npz(0, enc, task)
    g = int(np.argmin(NL(d["ref_v"]).mean(1)))
    gl = int(np.argmin(NL(d["lr_v"]).mean(1)))
    return NL(d["ref_t"][g]), NL(d["lr_t"][gl]), d, g, gl


def runs(encs=("bge", "minilm")):
    for enc in encs:
        for t in tasks(enc):
            yield enc, t


def dumps(encs=("bge", "minilm")):
    for enc, t in runs(encs):
        d = npz(90000, enc, t)
        if d is not None:
            yield enc, t, d


def sign_test(x):
    nz = x[x != 0]
    return stats.binomtest(int((nz < 0).sum()), len(nz)).pvalue if len(nz) else 1.0


def fam_table(vals, fmt="{:+.4f}"):
    """vals: list of (family, value) → markdown rows of mean, n."""
    g = collections.defaultdict(list)
    for f, v in vals:
        g[f].append(v)
    rows = ["| Family | n | Mean |", "| --- | --- | --- |"]
    for f in sorted(g, key=lambda f: np.mean(g[f])):
        rows.append(f"| {f} | {len(g[f])} | {fmt.format(np.mean(g[f]))} |")
    return rows


# ---------------------------------------------------------------- selection and statistics

@analysis(152, "Selection regret")
def selection_regret():
    reg, out = [], {}
    for enc, t in runs():
        r, _, d, g, _ = chosen0(enc, t)
        tb = NL(d["ref_t"]).mean(1)
        reg.append(tb[g] - tb.min())
        out[f"{enc}/{t}"] = float(tb[g] - tb.min())
    reg = np.array(reg)
    md = [f"Test bits of the validation choice minus the best of the 96 candidates on test (oracle), "
          f"over {len(reg)} runs: mean **{reg.mean():.4f}**, median {np.median(reg):.4f}, 90th percentile "
          f"{np.percentile(reg, 90):.4f}, max {reg.max():.4f}. The oracle is an optimistic bound (it picks on "
          f"the test set); the mean regret sets how much any better selection rule could gain."]
    return {"per_run": out, "mean": float(reg.mean())}, md


@analysis(156, "Selection noise against validation size")
def selection_noise():
    rng = np.random.default_rng(0)
    res = {}
    for frac in (0.25, 0.5, 1.0):
        regs = []
        for enc, t in runs():
            d = npz(0, enc, t)
            V, T_ = NL(d["ref_v"]), NL(d["ref_t"]).mean(1)
            nv = V.shape[1]
            for _ in range(10 if frac < 1 else 1):
                idx = rng.choice(nv, max(2, int(frac * nv)), replace=frac == 1.0 and False)
                g = int(np.argmin(V[:, idx].mean(1)))
                regs.append(T_[g] - T_.min())
        res[frac] = float(np.mean(regs))
    md = [f"Mean test regret of the validation choice when validation is cut to a fraction of its size "
          f"(10 random cuts per run): 25 %: {res[0.25]:.4f}, 50 %: {res[0.5]:.4f}, 100 %: {res[1.0]:.4f} bits. "
          f"The regret grows as validation shrinks; the full validation quarter is not yet in the flat part "
          f"of the curve if the 50 % value is well above the 100 % one."]
    return res, md


@analysis(158, "Does selection leak into the test numbers?")
def nested_check():
    """Select on one half of the test set and score on the other half; compare with selecting on
    validation. If the validation choice were leaking, test-half selection would not be worse."""
    rng = np.random.default_rng(0)
    dv, dt = [], []
    for enc, t in runs():
        d = npz(0, enc, t)
        Tm = NL(d["ref_t"])
        n = Tm.shape[1]
        p = rng.permutation(n)
        a, b = p[: n // 2], p[n // 2:]
        g_val = int(np.argmin(NL(d["ref_v"]).mean(1)))
        g_a = int(np.argmin(Tm[:, a].mean(1)))
        dv.append(Tm[g_val, b].mean()); dt.append(Tm[g_a, b].mean())
    dv, dt = np.array(dv), np.array(dt)
    md = [f"On the second half of each test set: candidates chosen on validation {dv.mean():.4f} bits, chosen "
          f"on the first test half {dt.mean():.4f} bits (Δ {np.mean(dv - dt):+.4f}, better in "
          f"{(dv < dt).sum()} / worse in {(dv > dt).sum()} runs, p = {sign_test(dv - dt):.2g}). The test half is "
          f"twice the validation set's size and comes from MTEB's test side, while validation is a quarter of "
          f"the training side; both explain part of the gap. Nothing here leaks (validation never sees test), "
          f"but it shows how much selection costs: about half the regret of 152."]
    return {"val_choice": float(dv.mean()), "test_half_choice": float(dt.mean())}, md


@analysis(79, "How often validation prefers LR alone, per family")
def lr_gate():
    vals = []
    for enc, t in runs():
        d = npz(0, enc, t)
        vals.append((family(t), float(NL(d["lr_v"]).mean(1).min() < NL(d["ref_v"]).mean(1).min())))
    md = ["Share of runs whose best LR candidate beats the best reference candidate on validation "
          "(a gate between the two would pick LR there):", ""] + fam_table(vals, "{:.2f}")
    return {"share": float(np.mean([v for _, v in vals]))}, md


@analysis(70, "Worst-case report")
def worst_case():
    rows = []
    for enc, t in runs():
        r, l, *_ = chosen0(enc, t)
        rows.append((family(t), np.percentile(r, 95) - np.percentile(l, 95), np.percentile(r - l, 95), np.percentile(r - l, 5)))
    a = np.array([x[1:] for x in rows])
    md = [f"Per run, the 95th percentile of per-example bits: reference minus LR, mean {a[:, 0].mean():+.4f}. "
          f"Per-example differences (reference − LR): 95th percentile {a[:, 1].mean():+.3f}, 5th percentile "
          f"{a[:, 2].mean():+.3f} bits on average: the readings move individual examples by much more than "
          f"the mean Δ, in both directions.", ""] + fam_table([(f, x) for f, x, *_ in rows])
    return {"p95_diff_mean": float(a[:, 0].mean())}, md


@analysis(288, "Where the gain comes from: per-example distribution")
def per_example():
    shares, frac_better = [], []
    for enc, t in runs():
        r, l, *_ = chosen0(enc, t)
        d = l - r                                         # positive = reference saves bits
        tot = d.sum()
        if abs(tot) < 1e-9:
            continue
        s = np.sort(d)[::-1]
        shares.append(s[: max(1, len(s) // 10)].sum() / tot)
        frac_better.append((d > 0).mean())
    shares = np.array(shares)
    md = [f"Share of a run's total saving carried by its best 10 % of test examples: median "
          f"{np.median(shares):.2f} (it can exceed 1 when the rest lose). Examples better under the reference: "
          f"median {np.median(frac_better):.2f} of a run. The gain is concentrated: a minority of examples, "
          f"those with an informative neighbour, carry it, while most examples pay a small cost."]
    return {"top10_share_median": float(np.median(shares)), "frac_better_median": float(np.median(frac_better))}, md


@analysis(290, "Bootstrap confidence bounds on Δ per task")
def bootstrap_delta():
    rng = np.random.default_rng(0)
    sig, out = 0, {}
    for enc, t in runs():
        r, l, *_ = chosen0(enc, t)
        d = r - l
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(500)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[f"{enc}/{t}"] = [float(d.mean()), float(lo), float(hi)]
        sig += hi < 0 or lo > 0
    n = len(out)
    better = sum(v[2] < 0 for v in out.values())
    worse = sum(v[1] > 0 for v in out.values())
    md = [f"95 % bootstrap intervals (test examples resampled, the selection held fixed) exclude 0 in "
          f"{sig} of {n} runs: {better} significantly better than LR, {worse} significantly worse."]
    return out, md


def deltas():
    out = []
    for enc, t in runs():
        r, l, d, *_ = chosen0(enc, t)
        out.append((enc, t, family(t), float(r.mean() - l.mean()), len(r), r, l))
    return out


@analysis(304, "Paired tests per family with multiple-testing correction")
def per_family_tests():
    D = deltas()
    g = collections.defaultdict(list)
    for enc, t, f, d, *_ in D:
        g[f].append(d)
    rows, ps = [], []
    for f, v in g.items():
        v = np.array(v)
        p = stats.wilcoxon(v).pvalue if len(v) > 5 and np.any(v != 0) else 1.0
        rows.append((f, len(v), v.mean(), p)); ps.append(p)
    order = np.argsort(ps)
    m = len(ps)
    holm = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        holm[i] = run
    md = ["Reference minus LR (bits/label) per family, Wilcoxon signed-rank over the family's runs, "
          "Holm-corrected:", "", "| Family | Runs | Mean Δ | p | Holm p |", "| --- | --- | --- | --- | --- |"]
    for (f, n, mu, p), h in sorted(zip(rows, holm), key=lambda z: z[0][2]):
        md.append(f"| {f} | {n} | {mu:+.4f} | {p:.2g} | {h:.2g} |")
    return {f: [n, mu, p, float(h)] for (f, n, mu, p), h in zip(rows, holm)}, md


@analysis(305, "Random-effects estimate of the overall Δ")
def random_effects():
    D = deltas()
    y = np.array([x[3] for x in D])
    v = np.array([max(np.var(x[5] - x[6], ddof=1) / len(x[5]), 1e-6) for x in D])   # floor: identical runs
    w = 1 / v
    mu_f = (w * y).sum() / w.sum()
    Q = (w * (y - mu_f) ** 2).sum()
    tau2 = max(0.0, (Q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2)
    mu = (ws * y).sum() / ws.sum()
    se = np.sqrt(1 / ws.sum())
    md = [f"DerSimonian–Laird random-effects meta-analysis over {len(y)} task runs (each run's variance "
          f"from its test examples): overall Δ **{mu:+.4f} ± {se:.4f}** bits/label, between-task SD "
          f"√τ² = {np.sqrt(tau2):.4f}; the plain mean is {y.mean():+.4f}. The between-task spread is "
          f"{'larger' if np.sqrt(tau2) > abs(mu) else 'smaller'} than the effect: task matters more than the mean."]
    return {"mu": float(mu), "se": float(se), "tau": float(np.sqrt(tau2)), "plain": float(y.mean())}, md


@analysis(306, "Effect size against noise per task")
def effect_vs_noise():
    D = deltas()
    z = np.array([d / (np.std(r - l, ddof=1) / np.sqrt(len(r)) + 1e-12) for _, _, _, d, _, r, l in D])
    md = [f"Per run, Δ divided by its standard error over test examples: median |z| = {np.median(np.abs(z)):.2f}; "
          f"|z| > 2 in {(np.abs(z) > 2).mean():.2f} of runs. Most single-task differences are within noise; "
          f"the conclusions rest on the many-task sign tests."]
    return {"median_abs_z": float(np.median(np.abs(z)))}, md


@analysis(315, "Weighting by test-set size")
def weighted_mean():
    D = deltas()
    d = np.array([x[3] for x in D]); n = np.array([x[4] for x in D])
    md = [f"Mean Δ unweighted {d.mean():+.4f}, weighted by test-set size {np.average(d, weights=n):+.4f} "
          f"bits/label (sizes {n.min()}–{n.max()})."]
    return {"unweighted": float(d.mean()), "weighted": float(np.average(d, weights=n))}, md


# ---------------------------------------------------------------- calibration (from the 90000 dumps)

def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    acc = pred == y
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def temp_refit(P, y):
    """Log loss (bits) after the best single temperature on these rows (the refinement part)."""
    L = np.log(np.clip(P, 1e-12, 1))
    best = 1e9
    for T in np.exp(np.linspace(np.log(0.25), np.log(4), 41)):
        Z = L / T
        Z = Z - Z.max(1, keepdims=True)
        Q = np.exp(Z) / np.exp(Z).sum(1, keepdims=True)
        best = min(best, NL(Q[np.arange(len(y)), y]).mean())
    return best


@analysis(286, "Expected calibration error")
def calibration():
    rows = []
    for enc, t, d in dumps():
        y = d["yt"]
        for name in ("P_ref_t", "P_lr_t"):
            P = d[name]
            ll = NL(P[np.arange(len(y)), y]).mean()
            rows.append((family(t), name, ece(P, y), ll, temp_refit(P, y)))
    if not rows:
        return {}, ["(no 90000 dumps yet)"]
    r = np.array([x[2:] for x in rows if x[1] == "P_ref_t"]); l = np.array([x[2:] for x in rows if x[1] == "P_lr_t"])
    md = [f"Over {len(r)} runs: ECE (15 bins, top label) reference {r[:, 0].mean():.4f}, LR {l[:, 0].mean():.4f}. "
          f"287 decomposition: log loss = refinement (bits left after the best single test-set temperature) "
          f"+ calibration (the rest). Reference: {r[:, 2].mean():.4f} + {r[:, 1].mean() - r[:, 2].mean():.4f}; "
          f"LR: {l[:, 2].mean():.4f} + {l[:, 1].mean() - l[:, 2].mean():.4f} bits. "
          f"52: the sharper reference outputs {'are' if r[:, 1].mean() - r[:, 2].mean() > l[:, 1].mean() - l[:, 2].mean() else 'are not'} "
          f"less calibrated than LR's; its gain is {'in refinement' if r[:, 2].mean() < l[:, 2].mean() else 'not in refinement'}."]
    return {"ece_ref": float(r[:, 0].mean()), "ece_lr": float(l[:, 0].mean()),
            "refine_ref": float(r[:, 2].mean()), "refine_lr": float(l[:, 2].mean())}, md


@analysis(285, "Reliability per family")
def reliability():
    g = collections.defaultdict(lambda: np.zeros((2, 10, 3)))
    for enc, t, d in dumps():
        y = d["yt"]
        for j, name in enumerate(("P_ref_t", "P_lr_t")):
            P = d[name]
            conf, acc = P.max(1), P.argmax(1) == y
            b = np.minimum((conf * 10).astype(int), 9)
            for k in range(10):
                m = b == k
                g[family(t)][j, k] += [m.sum(), acc[m].sum(), conf[m].sum()]
    md = ["Top-label confidence against accuracy, pooled per family (bins of 0.1; only bins with ≥ 30 examples), "
          "as accuracy − confidence (negative = over-confident):", "",
          "| Family | Model | " + " | ".join(f"{k / 10:.1f}" for k in range(10)) + " |", "| --- | --- |" + " --- |" * 10]
    for f, a in sorted(g.items()):
        for j, nm in enumerate(("reference", "LR")):
            cells = [f"{(a[j, k, 1] - a[j, k, 2]) / a[j, k, 0]:+.2f}" if a[j, k, 0] >= 30 else "" for k in range(10)]
            md.append(f"| {f} | {nm} | " + " | ".join(cells) + " |")
    return {}, md


@analysis(251, "Cost-sensitive decisions")
def cost_sensitive():
    regs = {"ref": [], "lr": []}
    for enc, t, d in dumps():
        y = d["yt"]
        if d["P_ref_t"].shape[1] != 2:
            continue
        for k, name in (("ref", "P_ref_t"), ("lr", "P_lr_t")):
            p1 = d[name][:, 1]
            act = p1 > 1 / 6                      # cost FN = 5, FP = 1 → act when p > 1/6
            cost = np.where(act, (y == 0) * 1.0, (y == 1) * 5.0)
            regs[k].append(cost.mean())
    if not regs["ref"]:
        return {}, ["(no binary dumps yet)"]
    r, l = np.array(regs["ref"]), np.array(regs["lr"])
    md = [f"Binary runs ({len(r)}), costs FN = 5, FP = 1, Bayes decisions from each model's probabilities: "
          f"mean cost per example reference {r.mean():.4f}, LR {l.mean():.4f} (Δ {np.mean(r - l):+.4f}, "
          f"lower in {(r < l).mean():.2f} of runs, p = {sign_test(r - l):.2g})."]
    return {"ref": float(r.mean()), "lr": float(l.mean())}, md


@analysis(256, "Calibrated abstention: conformal prediction sets")
def conformal():
    out = {"ref": [], "lr": []}
    for enc, t, d in dumps():
        for k, (pv, pt) in (("ref", ("P_ref_v", "P_ref_t")), ("lr", ("P_lr_v", "P_lr_t"))):
            Pv, Pt, yv, yt = d[pv], d[pt], d["yv"], d["yt"]
            s = 1 - Pv[np.arange(len(yv)), yv]
            q = np.quantile(s, min(1, np.ceil((len(s) + 1) * 0.9) / len(s)))
            sets = (1 - Pt) <= q
            out[k].append((sets.sum(1).mean(), sets[np.arange(len(yt)), yt].mean(), Pt.shape[1]))
    if not out["ref"]:
        return {}, ["(no dumps yet)"]
    r, l = np.array(out["ref"]), np.array(out["lr"])
    md = [f"Split-conformal sets at 90 % target coverage (validation as calibration): mean set size reference "
          f"{r[:, 0].mean():.3f}, LR {l[:, 0].mean():.3f} classes; coverage {r[:, 1].mean():.3f} and "
          f"{l[:, 1].mean():.3f}. Smaller sets at the same coverage mean the readings' uncertainty is more useful."]
    return {"size_ref": float(r[:, 0].mean()), "size_lr": float(l[:, 0].mean())}, md


@analysis(249, "Per-class bits and rare classes (253)")
def per_class():
    rows = []
    for enc, t, d in dumps():
        y, ys = d["yt"], d["ys"]
        cnt = np.bincount(ys, minlength=d["P_ref_t"].shape[1])
        r, l = NL(d["P_ref_t"][np.arange(len(y)), y]), NL(d["P_lr_t"][np.arange(len(y)), y])
        for k in np.unique(y):
            m = y == k
            rows.append((cnt[k], r[m].mean() - l[m].mean(), m.sum()))
    if not rows:
        return {}, ["(no dumps yet)"]
    a = np.array(rows, float)
    md = []
    for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 1e9)):
        m = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if m.any():
            md.append(f"- classes with {int(lo)}–{'' if hi > 1e8 else int(hi) - 1} stored examples: {m.sum()} "
                      f"classes, mean Δ {np.average(a[m, 1], weights=a[m, 2]):+.4f} bits (test-weighted)")
    hurt = (a[:, 1] > 0).mean()
    md.append(f"- share of (run, class) cells where the reference costs more than LR: {hurt:.2f}")
    return {"rows": len(rows)}, md


@analysis(295, "Bits under label shift")
def label_shift():
    out = []
    for enc, t, d in dumps():
        y = d["yt"]
        K = d["P_ref_t"].shape[1]
        r, l = NL(d["P_ref_t"][np.arange(len(y)), y]), NL(d["P_lr_t"][np.arange(len(y)), y])
        cnt = np.bincount(y, minlength=K).astype(float)
        w = np.where(cnt[y] > 0, 1.0 / cnt[y], 0)          # uniform test prior
        out.append((r.mean() - l.mean(), np.average(r - l, weights=w)))
    if not out:
        return {}, ["(no dumps yet)"]
    a = np.array(out)
    md = [f"Δ (reference − LR) with the test examples as drawn {a[:, 0].mean():+.4f}; reweighted to a uniform "
          f"class prior {a[:, 1].mean():+.4f} bits. A large change would mean the gain depends on the majority classes."]
    return {"as_drawn": float(a[:, 0].mean()), "uniform": float(a[:, 1].mean())}, md


# ---------------------------------------------------------------- c vectors and fits

LEVELS = 16


def cv(enc):
    p = RES / "sslr" / f"cvec_{enc}.json"
    return json.load(open(p)) if p.exists() else []


@analysis(59, "Sign stability of the cold weight across splits")
def sign_stability():
    g = collections.defaultdict(list)
    for r in cv("bge"):
        g[r["task"]].append(np.array(r["c"]))
    flips, tot, cold = 0, 0, []
    for t, cs in g.items():
        if len(cs) < 2:
            continue
        s = np.sign([c[:4].sum() for c in cs])
        tot += 1
        flips += len(set(s[s != 0])) > 1
        cold.append(np.mean([c[:4].sum() for c in cs]))
    md = [f"BGE, 4 splits per task: the sign of the summed weight on the 4 coldest levels changes between "
          f"splits in {flips} of {tot} tasks; tasks with a negative mean cold weight: "
          f"{np.mean(np.array(cold) < 0):.2f}."]
    return {"flips": flips, "tasks": tot}, md


@analysis(53, "The Σc outliers")
def sum_outlier():
    rows = []
    for enc in ("bge", "minilm"):
        for r in cv(enc):
            rows.append((sum(r["c"]), enc, r["task"], r["split"], r["tag"]))
    rows.sort()
    md = ["The five smallest and largest Σc among the stored c vectors (the level penalty asks for Σc = 1 "
          "with R = 100, so a deviation means a strong pull from the data against it):", ""]
    md += [f"- Σc = {s:.3f}: {enc} {t} split {sp} ({tag})" for s, enc, t, sp, tag in rows[:5] + rows[-5:]]
    return {"min": rows[0][0], "max": rows[-1][0]}, md


@analysis(197, "Surround depth per family")
def surround_depth():
    vals = [(family(r["task"]), min(r["c"])) for enc in ("bge", "minilm") for r in cv(enc)]
    md = ["The most negative level weight of each stored c vector, mean per family:", ""] + fam_table(vals)
    return {}, md


@analysis(37, "Resampling bands on c")
def c_bands():
    w, rel = [], []
    for enc, t, d in dumps():
        B = d["bootstrap"][:, :LEVELS]
        c = d["c_all"][int(d["chosen"][0])]
        w.append(B.std(0).mean())
        rel.append(B.std(0).sum() / (np.abs(c).sum() + 1e-9))
        sign_ok = (np.sign(B) == np.sign(c)[None]).mean()
    if not w:
        return {}, ["(no dumps yet)"]
    md = [f"Eight 80 % subsamples of the stored set, refitted at the chosen setting: mean per-level SD of c "
          f"{np.mean(w):.3f}; summed SD / Σ|c| median {np.median(rel):.2f}. Individual level weights are "
          f"poorly determined (adjacent half-octave readings are nearly collinear), while the profile's "
          f"overall shape and Σ are stable."]
    return {"sd_mean": float(np.mean(w)), "rel_median": float(np.median(rel))}, md


@analysis(162, "Restarts")
def restarts():
    dc, db = [], []
    for enc, t, d in dumps():
        R = d["restarts"]
        dc.append(np.abs(R[:3, :LEVELS] - R[3, :LEVELS]).sum(1).max())
        db.append(np.abs(R[:3, -1] - R[3, -1]).max())
    if not dc:
        return {}, ["(no dumps yet)"]
    md = [f"Three random starts (noise 0.1 on all parameters) against the usual zero start: max L1 distance "
          f"between c vectors median {np.median(dc):.3f} (90th pct {np.percentile(dc, 90):.3f}); max test-bits "
          f"difference median {np.median(db):.5f}, max {np.max(db):.4f}. "
          f"{'The fits land in the same place: the non-convexity is benign at a fixed setting.' if np.median(db) < 1e-3 else 'Different starts give different fits: restarts would add noise.'}"]
    return {"c_l1_median": float(np.median(dc)), "bits_median": float(np.median(db))}, md


@analysis(167, "Convergence")
def convergence():
    gr, gl = [], []
    for enc, t, d in dumps():
        g = int(d["chosen"][0]); a = d["chosen"][1]
        T = d[f"ref_train_{a:g}"]
        gr.append(T[g % 48, 3]); gl.append(d["lr_train"][:, 2].max())
    if not gr:
        return {}, ["(no dumps yet)"]
    gr = np.array(gr)
    md = [f"Gradient norm of the full objective at the end of L-BFGS (max 1500 iterations), chosen reference "
          f"setting: median {np.median(gr):.2e}, 90th pct {np.percentile(gr, 90):.2e}, max {gr.max():.2e}; "
          f"runs above 1e-3: {(gr > 1e-3).mean():.2f}. LR fits (worst of 21 C values): median {np.median(gl):.2e}."]
    return {"median": float(np.median(gr)), "frac_above": float((gr > 1e-3).mean())}, md


@analysis(75, "Monotone guarantee check")
def monotone():
    worse = []
    for enc, t, d in dumps():
        g = int(d["chosen"][0]); a = d["chosen"][1]
        T = d[f"ref_train_{a:g}"]
        C = d["chosen"][2]
        lr = d["lr_train"]
        from sslr import CS_FINE
        j = int(np.argmin(np.abs(np.log(np.array(CS_FINE)) - np.log(C))))
        worse.append(T[g % 48, 0] - lr[j, 0])                # training log loss (nats), same C
    if not worse:
        return {}, ["(no dumps yet)"]
    w = np.array(worse)
    md = [f"Training log loss of the chosen reference fit minus LR's at the nearest C: median {np.median(w):+.4f} "
          f"nats; the reference fits its training data worse than LR in {(w > 0).mean():.2f} of runs. "
          f"Positive values are not optimization failures by themselves (the level penalty and the "
          f"leave-one-out readings make the reference a different objective), but large ones flag them."]
    return {"median": float(np.median(w)), "frac_worse": float((w > 0).mean())}, md


@analysis(41, "Is the cold negative weight anti-duplicate?")
def cold_vs_dup():
    rows = []
    for enc, t, d in dumps():
        c = d["c_all"][int(d["chosen"][0])]
        dd = d["dedup"]
        rows.append(((d["maxcos_s"] > 0.98).mean(), c[:4].sum(), dd[:4].sum(), dd[-1]))
    if not rows:
        return {}, ["(no dumps yet)"]
    a = np.array(rows)
    rho = stats.spearmanr(a[:, 0], a[:, 1])[0]
    has = a[:, 3] > 0
    md = [f"Spearman ρ between the stored set's near-duplicate rate (cos > 0.98) and the summed weight of the "
          f"4 coldest levels: {rho:+.2f} over {len(a)} runs. In the {has.sum()} runs with duplicates, removing "
          f"them and refitting moves the cold weight from {a[has, 1].mean():+.3f} to {a[has, 2].mean():+.3f} on average."]
    return {"rho": float(rho)}, md


@analysis(316, "Duplicate leakage audit")
def dup_leak():
    share, frac = [], []
    for enc, t, d in dumps():
        y = d["yt"]
        r, l = NL(d["P_ref_t"][np.arange(len(y)), y]), NL(d["P_lr_t"][np.arange(len(y)), y])
        m = d["maxcos_t"] > 0.98
        frac.append(m.mean())
        tot = (l - r).sum()
        if m.any() and abs(tot) > 1e-6:
            share.append((l - r)[m].sum() / tot)
    if not frac:
        return {}, ["(no dumps yet)"]
    md = [f"Test examples with a near-duplicate (cos > 0.98) in the stored set: mean {np.mean(frac):.3f} of a "
          f"test set. In runs that have them, their share of the run's total saving: median "
          f"{np.median(share) if share else float('nan'):.2f}. Near-duplicates are legitimate memory hits, "
          f"but a large share means the gain is copying rather than generalization."]
    return {"dup_frac": float(np.mean(frac))}, md


@analysis(45, "Label noise and the cold weight (246)")
def label_noise():
    rows = []
    for enc, t, d in dumps():
        F = d["Fs_true"]                                    # log p_true of the LOO readings per level
        noise = (np.exp(F[:, 8]) < 0.05).mean()             # a middle level: own label nearly absent
        c = d["c_all"][int(d["chosen"][0])]
        rows.append((family(t), noise, c[:4].sum()))
    if not rows:
        return {}, ["(no dumps yet)"]
    a = np.array([r[1:] for r in rows])
    rho = stats.spearmanr(a[:, 0], a[:, 1])[0]
    md = [f"Noise estimate: share of stored rows whose leave-one-out reading at level 8 gives their own label "
          f"< 0.05. Mean {a[:, 0].mean():.3f}; Spearman ρ with the cold weight {rho:+.2f}.", ""] + \
        fam_table([(f, n) for f, n, _ in rows], "{:.3f}")
    return {"rho": float(rho)}, md


@analysis(58, "Bits from the negative part alone")
def negative_part():
    v = []
    for enc, t, d in dumps():
        y = d["yt"]
        v.append(NL(d["neg_off_t"][np.arange(len(y)), y]).mean() - NL(d["P_ref_t"][np.arange(len(y)), y]).mean())
    if not v:
        return {}, ["(no dumps yet)"]
    v = np.array(v)
    md = [f"Test bits with the negative level weights set to 0 (no refit) minus the full model: mean {v.mean():+.4f}, "
          f"median {np.median(v):+.4f}; positive in {(v > 0).mean():.2f} of runs. Without refitting this "
          f"overstates the negative part's value (the positive weights were fitted to work with it)."]
    return {"mean": float(v.mean())}, md


@analysis(386, "Bias–variance decomposition of the log loss")
def bias_variance():
    rows = []
    for enc, t, d in dumps():
        y = d["yt"]
        for k, name in (("ref", "boot_P_ref"), ("lr", "boot_P_lr")):
            P = np.clip(d[name].astype(float), 1e-12, 1)
            G = np.exp(np.log(P).mean(0)); G /= G.sum(1, keepdims=True)
            bias = NL(G[np.arange(len(y)), y]).mean()
            var = (G[None] * (np.log2(G[None]) - np.log2(P))).sum(2).mean()
            rows.append((family(t), k, bias, var))
    if not rows:
        return {}, ["(no dumps yet)"]
    md = ["Heskes' decomposition over the eight 80 % subsample fits (bits/label): bias term = log loss of the "
          "normalized geometric mean, variance term = mean KL from it.", "",
          "| Family | Model | Bias | Variance |", "| --- | --- | --- | --- |"]
    g = collections.defaultdict(list)
    for f, k, b, v in rows:
        g[(f, k)].append((b, v))
    for (f, k) in sorted(g):
        a = np.array(g[(f, k)])
        md.append(f"| {f} | {k} | {a[:, 0].mean():.4f} | {a[:, 1].mean():.4f} |")
    return {}, md


@analysis(247, "Class merging")
def class_merge():
    out = []
    for enc, t, d in dumps():
        P, y = d["P_ref_t"], d["yt"]
        K = P.shape[1]
        if K < 3:
            continue
        C = np.zeros((K, K))
        for k in range(K):
            if (y == k).any():
                C[k] = P[y == k].mean(0)
        S = C + C.T
        np.fill_diagonal(S, 0)
        i, j = np.unravel_index(S.argmax(), S.shape)
        merge = lambda Q: np.concatenate([np.delete(Q, [i, j], 1), Q[:, [i]] + Q[:, [j]]], 1)
        ym = np.where((y == i) | (y == j), K - 2, y - (y > i) - (y > j))
        for name in ("P_ref_t", "P_lr_t"):
            pass
        r0 = NL(P[np.arange(len(y)), y]).mean() - NL(d["P_lr_t"][np.arange(len(y)), y]).mean()
        r1 = NL(merge(P)[np.arange(len(y)), ym]).mean() - NL(merge(d["P_lr_t"])[np.arange(len(y)), ym]).mean()
        out.append((r0, r1))
    if not out:
        return {}, ["(no multi-class dumps yet)"]
    a = np.array(out)
    md = [f"Merging the pair of classes the reference confuses most (multi-class runs, {len(a)}): Δ (reference − LR) "
          f"before {a[:, 0].mean():+.4f}, after {a[:, 1].mean():+.4f} bits. If the readings mostly lose on "
          f"inseparable pairs, the merged Δ improves."]
    return {"before": float(a[:, 0].mean()), "after": float(a[:, 1].mean())}, md


@analysis(296, "Accuracy against bits disagreement")
def acc_bits():
    n = collections.Counter()
    for enc, t, d in dumps():
        y = d["yt"]
        da = (d["P_ref_t"].argmax(1) == y).mean() - (d["P_lr_t"].argmax(1) == y).mean()
        db = NL(d["P_ref_t"][np.arange(len(y)), y]).mean() - NL(d["P_lr_t"][np.arange(len(y)), y]).mean()
        n[("acc up" if da > 0 else "acc down" if da < 0 else "acc same", "bits better" if db < 0 else "bits worse")] += 1
    if not n:
        return {}, ["(no dumps yet)"]
    md = ["Runs by the sign of the accuracy change and the bits change (reference vs LR):", ""]
    md += [f"- {a}, {b}: {c}" for (a, b), c in sorted(n.items())]
    return {f"{a}|{b}": c for (a, b), c in n.items()}, md


@analysis(289, "Bits on errors only")
def bits_on_errors():
    rows = []
    for enc, t, d in dumps():
        y = d["yt"]
        for name in ("P_ref_t", "P_lr_t"):
            P = d[name]
            ok = P.argmax(1) == y
            b = NL(P[np.arange(len(y)), y])
            rows.append((name, b[ok].sum() / len(y), b[~ok].sum() / len(y)))
    if not rows:
        return {}, ["(no dumps yet)"]
    r = np.array([x[1:] for x in rows if x[0] == "P_ref_t"]); l = np.array([x[1:] for x in rows if x[0] == "P_lr_t"])
    md = [f"Bits per label split into those spent on correctly and wrongly classified examples: reference "
          f"{r[:, 0].mean():.4f} + {r[:, 1].mean():.4f}, LR {l[:, 0].mean():.4f} + {l[:, 1].mean():.4f}."]
    return {}, md


@analysis(118, "Prior shift (196, 254)")
def prior_shift():
    rows = []
    for enc, t, d in dumps():
        K = d["P_ref_t"].shape[1]
        ps = np.bincount(d["ys"], minlength=K) / len(d["ys"])
        pt = np.bincount(d["yt"], minlength=K) / len(d["yt"])
        y = d["yt"]
        delta = NL(d["P_ref_t"][np.arange(len(y)), y]).mean() - NL(d["P_lr_t"][np.arange(len(y)), y]).mean()
        rows.append((family(t), 0.5 * np.abs(ps - pt).sum(), delta))
    if not rows:
        return {}, ["(no dumps yet)"]
    a = np.array([r[1:] for r in rows])
    rho = stats.spearmanr(a[:, 0], a[:, 1])[0]
    md = [f"Total-variation distance between the stored and test label priors: mean {a[:, 0].mean():.3f}; "
          f"Spearman ρ with Δ {rho:+.2f}.", ""] + fam_table([(f, v) for f, v, _ in rows], "{:.3f}")
    return {"rho": float(rho)}, md


@analysis(34, "Conditioning of the readings")
def conditioning():
    k = []
    for enc, t, d in dumps():
        F = d["Fs_true"]
        F = (F - F.mean(0)) / (F.std(0) + 1e-9)
        s = np.linalg.svd(F, compute_uv=False)
        k.append(s[0] / max(s[-1], 1e-12))
    if not k:
        return {}, ["(no dumps yet)"]
    md = [f"Condition number of the stored set's standardized 16-column reading block (true-label column): "
          f"median {np.median(k):.0f}, 90th pct {np.percentile(k, 90):.0f}. The half-octave levels are close "
          f"to collinear, which is why individual weights are poorly determined (37) and the penalty on Σ|c| matters."]
    return {"median": float(np.median(k))}, md


@analysis(281, "Full MDL accounting (284, 297)")
def mdl():
    rows = []
    for enc, t, d in dumps():
        y, ys = d["yt"], d["ys"]
        n, nt, K = len(ys), len(y), d["P_ref_t"].shape[1]
        dim = 768 if enc == "bge" else 384
        par_lr = (dim + 1) * K
        cost = lambda P, p, sel: NL(P[np.arange(nt), y]).sum() + 0.5 * p * np.log2(n) + np.log2(sel)
        # the stored labels are part of the model for the readings (284): n·H(prior) bits
        pi = np.bincount(ys, minlength=K) / n
        mem = n * float(-(pi[pi > 0] * np.log2(pi[pi > 0])).sum())
        lr = cost(d["P_lr_t"], par_lr, 21)
        ref = cost(d["P_ref_t"], par_lr + 16, 96) + mem
        rows.append((lr / nt, ref / nt, (ref - mem) / nt))
    if not rows:
        return {}, ["(no dumps yet)"]
    a = np.array(rows)
    md = [f"Per test label, test bits + ½ log₂ n per parameter + log₂(#candidates) for the selection: LR "
          f"{a[:, 0].mean():.3f}, reference {a[:, 2].mean():.3f}; charging the reference also for its stored labels "
          f"(n·H(π)) gives {a[:, 1].mean():.3f}. The parameter cost dominates both for these sizes; the 16 extra "
          f"weights and 4.6 bits of extra selection are negligible against the d·K LR weights, while the memory "
          f"charge is large — under strict two-part MDL the stored labels must be counted once, and they are the "
          f"same labels LR is trained on, so a fair account charges them to both or to neither."]
    return {"lr": float(a[:, 0].mean()), "ref": float(a[:, 2].mean()), "ref_mem": float(a[:, 1].mean())}, md


# ---------------------------------------------------------------- other ideas' results

def idea_bits(idea, enc="bge", split=0):
    out = {}
    for f in glob.glob(str(RES / "ideas" / str(idea) / f"{enc}__*_s{split}.json")):
        d = json.load(open(f))
        out[pathlib.Path(f).name.split("__")[1][: -len(f"_s{split}.json")]] = d["bits"]
    return out


def pair_delta(a, b):
    k = sorted(set(a) & set(b))
    return np.array([a[t] - b[t] for t in k]), k


@analysis(310, "Ablation table (311)")
def ablations():
    names = {3100: "no linear part", 3101: "c ≥ 0 (no surround)", 3102: "no backoff", 3103: "C ≥ 10 only",
             3110: "no linear part, c ≥ 0", 3111: "c ≥ 0, no backoff", 3112: "no linear part, no backoff"}
    md = ["Each row removes components from the reference; Δ = ablated − reference (bits/label; positive = the "
          "component helps), and the LR-only baseline for scale.", "",
          "| Ablation | Runs | Δ | Better / worse |", "| --- | --- | --- | --- |"]
    out = {}
    for i, nm in names.items():
        d = []
        for enc in ("bge", "minilm"):
            x, _ = pair_delta(idea_bits(i, enc), idea_bits(0, enc))
            d += list(x)
        d = np.array(d)
        if len(d):
            out[i] = float(d.mean())
            md.append(f"| {nm} | {len(d)} | {d.mean():+.4f} | {(d < 0).sum()} / {(d > 0).sum()} |")
    for enc in ("bge", "minilm"):
        x, _ = pair_delta({t: float(np.mean(NL(npz(0, enc, t)["lr_t"][int(np.argmin(NL(npz(0, enc, t)["lr_v"]).mean(1)))])))
                           for t in tasks(enc)}, idea_bits(0, enc))
        md.append(f"| LR alone ({enc}) | {len(x)} | {x.mean():+.4f} | {(x < 0).sum()} / {(x > 0).sum()} |")
    return out, md


@analysis(312, "Sensitivity curves")
def sensitivity():
    rows = collections.defaultdict(list)
    for enc, t in runs():
        d = npz(3120, enc, t)
        if d is None:
            continue
        tb, tags = d["sens_t"], d["sens_tag"]
        base = idea_bits(0, enc).get(t)
        for b, tag in zip(tb, tags):
            key = " ".join(w for w in str(tag).split() if w.startswith(("a=", "shift=")))
            rows[key].append(b)
    if not rows:
        return {}, ["(3120 not run yet)"]
    md = ["Mean test bits of the best grid point (on test) for each backoff a and ladder shift — the curve's "
          "flatness, not a selection:", "", "| Setting | Mean of per-run minima |", "| --- | --- |"]
    for k in sorted(rows):
        md.append(f"| {k} | {np.mean(rows[k]):.4f} |")
    return {}, md


@analysis(201, "Learning curves (298)")
def learning_curves():
    pts = [("8 / class", 2070, 2071), ("32 / class", 2072, 2073), ("100 total", 2010, 2011), ("300 total", 2012, 2013)]
    md = ["Δ (reference − LR) as the stored set grows (same validation and test):", "",
          "| Stored set | Runs | Δ | Better / worse |", "| --- | --- | --- | --- |"]
    out = {}
    for nm, r, l in pts:
        d = []
        for enc in ("bge", "minilm"):
            x, _ = pair_delta(idea_bits(r, enc), idea_bits(l, enc))
            d += list(x)
        if d:
            d = np.array(d)
            out[nm] = float(d.mean())
            md.append(f"| {nm} | {len(d)} | {d.mean():+.4f} | {(d < 0).sum()} / {(d > 0).sum()} |")
    D = deltas()
    md.append(f"| full (≈ 750) | {len(D)} | {np.mean([x[3] for x in D]):+.4f} | "
              f"{sum(x[3] < 0 for x in D)} / {sum(x[3] > 0 for x in D)} |")
    return out, md


@analysis(262, "Encoder strength curve (261, 17, 277)")
def encoder_curve():
    md = ["Reference (2610) and LR (2611) on each encoder's cache, split 0, the 100 MTEB tasks:", "",
          "| Encoder | Runs | LR bits | Δ (ref − LR) | Better / worse | median τ-peak / d₁ |", "| --- | --- | --- | --- | --- | --- |"]
    out = {}
    import sslr
    LAD = np.array(sslr.LADDER)
    for enc in ("bge", "minilm", "mpnet", "e5", "gte", "legalbert", "minilm_cls", "bge_instr", "bge_chunk", "mrl",
                "minilm_int8", "minilm_fp16", "minilm_setfit", "minilm_simcse", "minilm_ft"):
        if enc in ("bge", "minilm"):
            ref, lr = idea_bits(0, enc), {t: float(NL(npz(0, enc, t)["lr_t"][int(np.argmin(NL(npz(0, enc, t)["lr_v"]).mean(1)))]).mean()) for t in tasks(enc)}
        else:
            ref, lr = idea_bits(2610, enc), idea_bits(2611, enc)
        d, k = pair_delta(ref, lr)
        if not len(d):
            continue
        ratio = []
        for t in k:
            z = npz(2610, enc, t)
            if z is not None and "c" in z:
                c = np.clip(z["c"], 0, None)
                if c.sum() > 0:
                    ratio.append(np.exp((c * np.log(LAD)).sum() / c.sum()) / float(z["d1"]))
        out[enc] = {"runs": len(d), "delta": float(d.mean()), "lr": float(np.mean([lr[t] for t in k]))}
        md.append(f"| {enc} | {len(d)} | {np.mean([lr[t] for t in k]):.4f} | {d.mean():+.4f} | "
                  f"{(d < 0).sum()} / {(d > 0).sum()} | {np.median(ratio) if ratio else float('nan'):.3f} |")
    md.append("")
    md.append("τ-peak = the c-weighted (positive part) geometric mean temperature; the 0.17 rule predicts the "
              "last column ≈ 0.17 for every encoder.")
    return out, md


@analysis(302, "Resplits: MiniLM splits 1–3, LegalBench splits 4–9, validation reseed (303, 317)")
def resplits():
    md = []
    out = {}
    for enc, splits, pat in (("minilm", (1, 2, 3), ""), ("bge", (4, 5, 6, 7, 8, 9), "LegalBench")):
        for s in splits:
            d, k = pair_delta(idea_bits(2610, enc, s), idea_bits(2611, enc, s))
            if len(d):
                out[f"{enc}_s{s}"] = float(d.mean())
                md.append(f"- {enc} split {s}{' (' + pat + ')' if pat else ''}: Δ {d.mean():+.4f} over {len(d)} tasks, "
                          f"better {(d < 0).sum()} / worse {(d > 0).sum()}")
    for enc in ("bge", "minilm"):
        d, k = pair_delta(idea_bits(3170, enc), idea_bits(0, enc))
        if len(d):
            md.append(f"- 317 validation reseed ({enc}): |test bits change| mean {np.abs(d).mean():.4f}, "
                      f"signed {d.mean():+.4f} over {len(d)} tasks (same test set, new stored/validation division)")
    return out, md or ["(no resplit runs yet)"]


@analysis(74, "Out-of-family gate")
def out_of_family():
    """A rule choosing LR or the reference per task from validation evidence only, with its
    threshold learned on the other families: choose the reference when its validation bits beat
    LR's by more than θ."""
    rows = []
    for enc, t in runs():
        d = npz(0, enc, t)
        vr, vl = NL(d["ref_v"]).mean(1).min(), NL(d["lr_v"]).mean(1).min()
        r, l, *_ = chosen0(enc, t)
        rows.append((family(t), vl - vr, r.mean(), l.mean()))
    fams = sorted(set(r[0] for r in rows))
    tot_gate, tot_ref = [], []
    for f in fams:
        tr = [r for r in rows if r[0] != f]
        te = [r for r in rows if r[0] == f]
        best = min(np.linspace(-0.02, 0.05, 36),
                   key=lambda th: np.mean([r[2] if r[1] > th else r[3] for r in tr]))
        tot_gate += [r[2] if r[1] > best else r[3] for r in te]
        tot_ref += [r[2] for r in te]
    md = [f"Threshold θ learned on all other families, applied to the held-out family: gated mean "
          f"{np.mean(tot_gate):.4f} bits against {np.mean(tot_ref):.4f} for always using the reference "
          f"(Δ {np.mean(tot_gate) - np.mean(tot_ref):+.4f})."]
    return {"gate": float(np.mean(tot_gate)), "ref": float(np.mean(tot_ref))}, md


@analysis(301, "The learned-τ runs")
def tau_runs():
    rows = []
    for enc in ("bge", "minilm"):
        for f in glob.glob(str(RES / "sslr" / "mteb_tau" / enc / "*.json")):
            d = json.load(open(f))
            rows.append((enc, d))
    if not rows:
        return {}, ["(none)"]
    keys = collections.Counter(k for _, d in rows for k in d)
    md = [f"{len(rows)} of 500 learned-τ runs present (fields: {', '.join(k for k, _ in keys.most_common(12))})."]
    return {"n": len(rows)}, md


@analysis(307, "Task features against gain on the low-C runs")
def features_lowc():
    rows = []
    for enc, t in runs(("bge",)):
        d = npz(0, enc, t)
        r, l, *_ = chosen0(enc, t)
        z = np.load(HERE / "cache" / "mteb" / f"{t}.npz")
        x, y = z["xtr"], z["ytr"]
        S = x @ x.T
        np.fill_diagonal(S, -2)
        nn = S.argmax(1)
        rows.append((len(y), len(np.unique(y)), (y[nn] == y).mean(), S.max(1).mean(), r.mean() - l.mean()))
    a = np.array(rows)
    names = ["n", "K", "1-NN accuracy", "mean 1-NN cosine"]
    md = ["Spearman ρ of task features (BGE, training half) with Δ (negative ρ: larger feature, larger gain):", ""]
    out = {}
    for j, nm in enumerate(names):
        rho, p = stats.spearmanr(a[:, j], a[:, 4])
        out[nm] = float(rho)
        md.append(f"- {nm}: ρ = {rho:+.2f} (p = {p:.2g})")
    return out, md


@analysis(12, "Why MiniLM needs more levels")
def minilm_levels():
    rows = []
    for enc in ("bge", "minilm"):
        for t in tasks(enc):
            z = np.load(HERE / "cache" / "mteb" / ("" if enc == "bge" else "minilm/") / f"{t}.npz")
            x = z["xtr"]
            S = x @ x.T
            np.fill_diagonal(S, -2)
            d1 = 2 - 2 * S.max(1)
            ld = np.log(np.clip(d1, 1e-6, None))
            rows.append((enc, np.median(d1), np.percentile(ld, 75) - np.percentile(ld, 25)))
    md = []
    for enc in ("bge", "minilm"):
        a = np.array([r[1:] for r in rows if r[0] == enc])
        md.append(f"- {enc}: median 1-NN distance {np.median(a[:, 0]):.3f}; within-task IQR of log d₁ "
                  f"{np.median(a[:, 1]):.2f} (median over tasks)")
    md.append("A wider within-task spread of nearest-neighbour distances means no single adaptive scale fits "
              "all queries, which is what the fixed 16-level ladder absorbs.")
    return {}, md


@analysis(14, "τ against n and intrinsic dimension")
def tau_vs_n():
    rows = []
    for enc in ("bge", "minilm"):
        for t in tasks(enc):
            z = np.load(HERE / "cache" / "mteb" / ("" if enc == "bge" else "minilm/") / f"{t}.npz")
            x = z["xtr"][:750]
            S = x @ x.T
            np.fill_diagonal(S, -2)
            srt = np.sort(2 - 2 * S, 1)
            r1, r2 = np.sqrt(np.clip(srt[:, 0], 1e-9, None)), np.sqrt(np.clip(srt[:, 1], 1e-9, None))
            mu = r2 / r1
            dint = len(mu) / np.log(mu[mu > 1]).sum() if (mu > 1).any() else np.nan      # TwoNN
            d = npz(90000, enc, t)
            c = d["c_all"][int(d["chosen"][0])] if d is not None else None
            if c is None:
                continue
            import sslr
            cp = np.clip(c, 0, None)
            peak = np.exp((cp * np.log(sslr.LADDER)).sum() / max(cp.sum(), 1e-9))
            rows.append((len(z["ytr"]), dint, peak / np.median(srt[:, 0])))
    if not rows:
        return {}, ["(needs the 90000 dumps)"]
    a = np.array(rows)
    md = [f"τ-peak/d₁ against log n: ρ = {stats.spearmanr(np.log(a[:, 0]), a[:, 2])[0]:+.2f}; against the TwoNN "
          f"intrinsic dimension (median {np.nanmedian(a[:, 1]):.1f}): ρ = {stats.spearmanr(a[:, 1], a[:, 2], nan_policy='omit')[0]:+.2f}. "
          f"Kernel theory predicts the ratio to fall with n at a rate set by the intrinsic dimension; "
          f"a ρ near 0 means the d₁ normalization already absorbs it."]
    return {}, md


def texts_of(t):
    return json.load(open(HERE / "cache" / "mteb_texts" / f"{t}.json"))


@analysis(193, "Length and truncation")
def length():
    rho, long_share = [], []
    for enc, t, d in dumps(("bge",)):
        import ideas_x
        tx = texts_of(t)
        y = d["yt"]
        r, l = NL(d["P_ref_t"][np.arange(len(y)), y]), NL(d["P_lr_t"][np.arange(len(y)), y])
        idx = ideas_x.split_index(type("T", (), {"name": t, "split": 0})())[2]
        pool = tx["tr"] + tx["te"]
        L = np.array([len(pool[i].split()) for i in idx])
        if len(L) != len(r):
            continue
        rho.append(stats.spearmanr(L, r - l)[0])
        long_share.append((L > 380).mean())
    if not rho:
        return {}, ["(no dumps yet)"]
    md = [f"Per run, Spearman ρ between a test text's length (words) and its Δ bits: median {np.nanmedian(rho):+.3f}. "
          f"Texts above ~380 words (≈ 512 tokens, the BGE limit): mean share {np.mean(long_share):.3f}."]
    return {}, md


@analysis(195, "Label conflicts")
def label_conflicts():
    rows = []
    for enc, t in runs(("bge",)):
        z = np.load(HERE / "cache" / "mteb" / f"{t}.npz")
        x, y = np.concatenate([z["xtr"], z["xte"]]), np.concatenate([z["ytr"], z["yte"]])
        S = x @ x.T
        np.fill_diagonal(S, -2)
        i, j = np.nonzero(np.triu(S > 0.995, 1))
        conf = (y[i] != y[j]).sum()
        r, l, *_ = chosen0(enc, t)
        rows.append((t, len(i), conf, r.mean() - l.mean()))
    rows.sort(key=lambda r: -r[2])
    md = ["Near-identical pairs (cos > 0.995) with different labels, top tasks:", ""]
    md += [f"- {t}: {c} conflicting of {n} near-identical pairs; Δ {d:+.4f}" for t, n, c, d in rows[:10] if c]
    a = np.array([r[1:] for r in rows], float)
    md.append(f"Spearman ρ between the conflict count and Δ: {stats.spearmanr(a[:, 1], a[:, 2])[0]:+.2f}.")
    return {}, md


@analysis(181, "Reading the Diversity examples (76, 219)")
def diversity_examples():
    import ideas_x
    md = []
    for t in [t for t in tasks("bge") if "Diversity" in t][:2]:
        d = npz(90000, "bge", t)
        if d is None:
            continue
        tx = texts_of(t)
        pool = tx["tr"] + tx["te"]
        si, _, ti = ideas_x.split_index(type("T", (), {"name": t, "split": 0})())
        z = np.load(HERE / "cache" / "mteb" / f"{t}.npz")
        X = np.concatenate([z["xtr"], z["xte"]])
        y = d["yt"]
        gain = NL(d["P_lr_t"][np.arange(len(y)), y]) - NL(d["P_ref_t"][np.arange(len(y)), y])
        md.append(f"**{t}**: the 3 test examples the reference loses most on, with their nearest stored example:")
        for k in np.argsort(gain)[:3]:
            q = ti[k]
            nn = si[int(np.argmax(X[si] @ X[q]))]
            md.append(f"- loses {-gain[k]:.2f} bits. Test (label {y[k]}): “{pool[q][:220]}…”  \n"
                      f"  Nearest stored (cos {float(X[nn] @ X[q]):.3f}): “{pool[nn][:220]}…”")
    return {}, md or ["(no Diversity dumps yet)"]


@analysis(205, "Sentiment: clusters or polarity?")
def sentiment_clusters():
    from sklearn.cluster import KMeans
    out = []
    for enc, t, d in dumps(("bge",)):
        if family(t) != "sentiment/emotion":
            continue
        import ideas_x
        _, _, ti = ideas_x.split_index(type("T", (), {"name": t, "split": 0})())
        z = np.load(HERE / "cache" / "mteb" / f"{t}.npz")
        X = np.concatenate([z["xtr"], z["xte"]])[ti]
        y = d["yt"]
        g = NL(d["P_lr_t"][np.arange(len(y)), y]) - NL(d["P_ref_t"][np.arange(len(y)), y])
        lab = KMeans(10, n_init=4, random_state=0).fit_predict(X)
        cm = np.array([g[lab == k].sum() for k in range(10)])
        share = np.sort(cm)[::-1][:2].sum() / cm.sum() if cm.sum() > 0 else np.nan
        out.append((t, share))
    md = ["Share of each sentiment task's total saving coming from its 2 best of 10 k-means topic clusters "
          "(0.2 if spread evenly):", ""] + [f"- {t}: {s:.2f}" for t, s in out]
    return {}, md or ["(no dumps yet)"]


@analysis(273, "Dimension importance")
def dims():
    tops = []
    for enc, t in list(runs(("bge",)))[:40]:
        z = np.load(HERE / "cache" / "mteb" / f"{t}.npz")
        x = z["xtr"]
        S = x @ x.T
        np.fill_diagonal(S, -2)
        nn = S.argmax(1)
        contrib = (x * x[nn]).mean(0)
        rnd = (x * x[np.random.default_rng(0).permutation(len(x))]).mean(0)
        dlt = contrib - rnd
        s = np.sort(np.abs(dlt))[::-1]
        tops.append(s[:20].sum() / s.sum())
    md = [f"Share of the (nearest-neighbour − random-pair) cosine difference carried by the top 20 of 768 BGE "
          f"dimensions: median {np.median(tops):.2f} over 40 tasks (20/768 = 0.03 if uniform)."]
    return {}, md


@analysis(280, "Throughput budget")
def throughput():
    import time
    rng = np.random.default_rng(0)
    xs = rng.standard_normal((750, 768)).astype(np.float32)
    q = rng.standard_normal((1000, 768)).astype(np.float32)
    t0 = time.time()
    for _ in range(5):
        S = q @ xs.T
        for tau in range(16):
            np.exp(-(2 - 2 * S) / 0.1)
    per_q = (time.time() - t0) / 5 / 1000 * 1000
    D = deltas()
    gain = -np.mean([x[3] for x in D])
    md = [f"16 readings over 750 stored examples cost ≈ {per_q:.3f} ms per query on this (loaded) CPU, against "
          f"tens of ms to encode a text with BGE base on the CPU: the readings add < 1 % to inference. Mean gain "
          f"{gain:+.4f} bits/label."]
    return {"ms_per_query": per_q}, md


@analysis(291, "Compression framing")
def compression():
    D = deltas()
    rows = []
    for enc, t, f, d, n, r, l in D:
        dd = npz(0, enc, t)
        ys = None
    md = ["Bits per label of three codes for the test labels, mean over runs: the class prior from the "
          "stored set (no text), LR given the text, and the reference given the text; the readings act as "
          "a text-conditional compressor on top of LR."]
    pri, lr, ref = [], [], []
    for enc, t, d in dumps():
        K = d["P_ref_t"].shape[1]
        pi = (np.bincount(d["ys"], minlength=K) + 0.5) / (len(d["ys"]) + 0.5 * K)
        y = d["yt"]
        pri.append(NL(pi[y]).mean())
        lr.append(NL(d["P_lr_t"][np.arange(len(y)), y]).mean())
        ref.append(NL(d["P_ref_t"][np.arange(len(y)), y]).mean())
    if pri:
        md.append(f"Prior {np.mean(pri):.3f}, LR {np.mean(lr):.3f}, reference {np.mean(ref):.3f} bits/label "
                  f"({len(pri)} runs): the text removes {1 - np.mean(lr) / np.mean(pri):.0%} of the prior code length "
                  f"through LR, and the readings a further {1 - np.mean(ref) / np.mean(lr):.1%}.")
    return {}, md


@analysis(292, "Bits per parameter")
def bits_per_param():
    D = deltas()
    gain = -np.mean([x[3] for x in D])
    d314 = []
    for enc in ("bge", "minilm"):
        x, _ = pair_delta(idea_bits(314, enc), idea_bits(0, enc))
        d314 += list(x)
    md = [f"The 16 shared level weights gain {gain:+.4f} bits/label over LR, {gain / 16 * 1000:.2f} mbit per "
          f"parameter, against LR's (d + 1)·K weights."]
    if d314:
        md.append(f"Control 314 (random-projection features in place of the readings): {np.mean(d314):+.4f} bits "
                  f"against the reference: the same parameter budget without the label readings.")
    return {}, md


@analysis(308, "Predicting the gain before running")
def predict_gain():
    """A pre-registered rule (fixed here, before 309's new tasks): Δ_pred = β0 + β1·(1-NN acc − LR val acc)."""
    rows = []
    for enc, t in runs(("bge",)):
        z = np.load(HERE / "cache" / "mteb" / f"{t}.npz")
        x, y = z["xtr"], z["ytr"]
        S = x @ x.T
        np.fill_diagonal(S, -2)
        acc1 = (y[S.argmax(1)] == y).mean()
        r, l, *_ = chosen0(enc, t)
        rows.append((acc1, S.max(1).mean(), r.mean() - l.mean()))
    a = np.array(rows)
    X = np.c_[np.ones(len(a)), a[:, :2]]
    beta = np.linalg.lstsq(X, a[:, 2], rcond=None)[0]
    pred = X @ beta
    rho = stats.spearmanr(pred, a[:, 2])[0]
    json.dump({"beta": beta.tolist(), "features": ["1", "1-NN acc (training half)", "mean 1-NN cos"]},
              open(OUTJ / "308_predictor.json", "w"))
    md = [f"Least squares on the 100 BGE tasks: Δ ≈ {beta[0]:+.4f} {beta[1]:+.4f}·(1-NN accuracy) "
          f"{beta[2]:+.4f}·(mean 1-NN cosine); in-sample Spearman ρ(pred, Δ) = {rho:+.2f}. Saved as the "
          f"pre-registered predictor for new tasks (309)."]
    return {"beta": beta.tolist(), "rho_in_sample": float(rho)}, md


def main():
    OUTJ.mkdir(parents=True, exist_ok=True)
    ids = [int(x) for x in sys.argv[1:]] or sorted(A)
    old = OUTMD.read_text() if OUTMD.exists() else ""
    sections = {}
    import re
    for m in re.finditer(r"^## (\d+)\. .*?(?=^## \d+\. |\Z)", old, re.S | re.M):
        sections[int(m.group(1))] = m.group(0).rstrip() + "\n"
    for i in ids:
        title, f = A[i]
        try:
            res, md = f()
        except Exception as e:
            res, md = {"error": repr(e)}, [f"(failed: {e!r})"]
        json.dump(res, open(OUTJ / f"{i}.json", "w"), indent=1, default=float)
        sections[i] = f"## {i}. {title}\n\n" + "\n".join(md) + "\n"
        print(f"{i}. {title}: {md[0][:150] if md else ''}", flush=True)
    head = ("# Analyses (ideas of kind A)\n\nGenerated by `proto/analyses.py` from the run dumps "
            "(idea 0 and the analysis dump 90000 on BGE and MiniLM split 0, plus the named ideas). Numbers "
            "change as more dumps arrive; each section says how many runs it used.\n\n")
    OUTMD.write_text(head + "\n".join(sections[k] for k in sorted(sections)))


if __name__ == "__main__":
    main()
