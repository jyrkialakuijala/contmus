"""Banking77 (77 intents, 10 003 training and 3 080 test queries) on frozen
sentence embeddings, with the stored-sample model of pointwise.py.

Every stored training query is a key, its intent is the value. Distances are
squared Euclidean distances between unit-length embeddings (2 − 2·cosine).
For every temperature on a grid:

    untrained        soft nearest neighbours: nothing is trained
    backoff only     one temperature; only the backoff strength is trained
    metric           one temperature; per-dimension metric and backoff trained
    lin +1.25/-0.25  metric, fixed linear contrast with a reading at 2τ
    log +1.25/-0.25  the same contrast in log-probability (sharpen)
    log +0.75/+0.25  log-space mix with positive weights (back off)
    log learned      log-space weights over (τ, 2τ) learned with the metric
    per-sample       metric and one temperature factor per stored query

A quarter of the training set is held out for validation; models store and
train on the rest, and the temperature with the fewest validation bits is
used. The test set only reports. Baseline: logistic regression on the same
embeddings and the same split, regularization chosen on validation.

    python3 banking77.py all-MiniLM-L6-v2 --shots 10 --seeds 5
    python3 banking77.py all-MiniLM-L6-v2 --seeds 2          # full training set
"""
import argparse
import pathlib
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import pointwise as pw

DIR = pathlib.Path(__file__).parent / "cache" / "banking77"


@torch.no_grad()
def evaluate(m, x, y):
    """Mean bits/label and accuracy."""
    chunk = max(64, 2_500_000 // len(m.X))
    bits, hit = [], []
    for i in range(0, len(y), chunk):
        p = m(torch.tensor(x[i:i + chunk]))
        t = torch.tensor(y[i:i + chunk])
        bits.append(-torch.log2(p[torch.arange(len(t)), t]).cpu().numpy())
        hit.append((p.argmax(1) == t).cpu().numpy())
    return np.concatenate(bits).mean(), np.concatenate(hit).mean()


def lr_eval(clf, x, y, n_classes):
    p = np.full((len(y), n_classes), 1e-12)
    p[:, clf.classes_] = clf.predict_proba(x)
    return -np.log2(p[np.arange(len(y)), y]).mean(), (p.argmax(1) == y).mean()


def variants(t):
    M = dict(norm_metric=True, steps=300, cosine=True)
    two = dict(M, fixed_taus=[t, 2 * t])
    return [
        ("untrained", dict(M, fixed_taus=[t], fixed_weights=[1.0], learn_metric=False)),
        ("backoff only", dict(M, fixed_taus=[t], fixed_weights=[1.0], iso=True)),
        ("metric", dict(M, fixed_taus=[t], fixed_weights=[1.0])),
        ("lin +1.25/-0.25", dict(two, fixed_weights=[1.25, -0.25])),
        ("log +1.25/-0.25", dict(two, fixed_weights=[1.25, -0.25], mix_space="log")),
        ("log +0.75/+0.25", dict(two, fixed_weights=[0.75, 0.25], mix_space="log")),
        ("log learned", dict(two, mix_space="log")),
        ("per-sample", dict(M, ladder=False, levels=1, tau0=t, per_point=True,
                            smooth=100.0, tau_reg=t)),
    ]


def ladder_variants(tau0, base):
    """16 temperatures tau0·√2^j read at once and mixed with a 16-valued weight
    vector whose entries sum to 1; the weights start with everything on the
    level nearest to `base` and are trained with the metric."""
    L = dict(norm_metric=True, steps=600, cosine=True, levels=16, tau0=tau0, base_tau=base)
    return [
        ("ladder16 signed, lin", dict(L, signed=True)),
        ("ladder16 signed, log", dict(L, signed=True, mix_space="log")),
        ("ladder16 signed, log, λ=1", dict(L, signed=True, mix_space="log", neg_penalty=1.0)),
        ("ladder16 positive, lin", dict(L, signed=False)),
        ("ladder16 positive, log", dict(L, signed=False, mix_space="log")),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder", type=float, default=0.0,
                    help="also fit the 16-level ladders, starting at this temperature")
    ap.add_argument("--only", nargs="+", default=None, help="restrict the per-τ variants")
    ap.add_argument("encoder")
    ap.add_argument("--shots", type=int, default=0)   # per class; 0 = full training set
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--levels", type=int, default=11)
    ap.add_argument("--tau0", type=float, default=0.005)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_device(args.device)

    d = np.load(DIR / f"{args.encoder}.npz")
    xall, yall, xte, yte = d["xtr"], d["ytr"], d["xte"], d["yte"]
    C = int(yall.max()) + 1
    taus = [float(t) for t in args.tau0 * 2.0 ** (np.arange(args.levels) / 2.0)]
    what = f"{args.shots} per class" if args.shots else "full training set"
    print(f"Banking77, encoder {args.encoder} ({xall.shape[1]} dims), {what}", flush=True)

    val, test, acc, extra, ladder_w = {}, {}, {}, {}, {}
    for s in range(args.seeds):
        t0 = time.time()
        rng = np.random.default_rng(700_000 + s)
        if args.shots:
            sub = np.concatenate([rng.permutation(np.flatnonzero(yall == c))[:args.shots]
                                  for c in range(C)])
        else:
            sub = np.arange(len(yall))
        perm = rng.permutation(sub)
        nv = len(perm) // 4
        iv, it = perm[:nv], perm[nv:]
        x, y, xv, yv = xall[it], yall[it], xall[iv], yall[iv]

        for cc in (1.0, 10.0, 100.0, 1000.0):
            clf = LogisticRegression(C=cc, max_iter=2000).fit(x, y)
            val.setdefault("logistic regression", {}).setdefault(s, {})[cc] = lr_eval(clf, xv, yv, C)[0]
            b, a = lr_eval(clf, xte, yte, C)
            test.setdefault("logistic regression", {}).setdefault(s, {})[cc] = b
            acc.setdefault("logistic regression", {}).setdefault(s, {})[cc] = a
        for t in taus:
            for name, kw in variants(t):
                if args.only and name not in args.only:
                    continue
                m = pw.fit(x, y, C, seed=s, **kw)
                val.setdefault(name, {}).setdefault(s, {})[t] = evaluate(m, xv, yv)[0]
                b, a = evaluate(m, xte, yte)
                test.setdefault(name, {}).setdefault(s, {})[t] = b
                acc.setdefault(name, {}).setdefault(s, {})[t] = a
                if name == "log learned":
                    extra.setdefault(s, {})[t] = m.level_weights().detach().cpu().numpy()
        if args.ladder:
            for name, kw in ladder_variants(args.tau0, args.ladder):
                m = pw.fit(x, y, C, seed=s, **kw)
                val.setdefault(name, {}).setdefault(s, {})[args.ladder] = evaluate(m, xv, yv)[0]
                b, a = evaluate(m, xte, yte)
                test.setdefault(name, {}).setdefault(s, {})[args.ladder] = b
                acc.setdefault(name, {}).setdefault(s, {})[args.ladder] = a
                ladder_w.setdefault(name, []).append(m.level_weights().detach().cpu().numpy())
        print(f"  seed {s}: {len(y)} stored + {len(yv)} validation, done in "
              f"{time.time() - t0:.0f}s", flush=True)

    print(f"\n{'model':<22}{'test bits':>16}{'accuracy':>10}   chosen setting per seed"
          f"      best on test")
    chosen = {}
    for name in val:
        sel = [min(val[name][s], key=val[name][s].get) for s in range(args.seeds)]
        b = np.array([test[name][s][k] for s, k in enumerate(sel)])
        a = np.array([acc[name][s][k] for s, k in enumerate(sel)])
        chosen[name] = b
        mean = {k: np.mean([test[name][s][k] for s in range(args.seeds)]) for k in test[name][0]}
        ko = min(mean, key=mean.get)
        print(f"{name:<22}{b.mean():>9.4f} ± {b.std() / np.sqrt(len(b)):.4f}{100 * a.mean():>9.2f}%   "
              + " ".join(f"{k:g}" for k in sel).ljust(28) + f"  {mean[ko]:.4f} at {ko:g}")
    print("\nPaired difference in test bits to 'metric' (negative is better):")
    for name in chosen:
        if name != "metric":
            dd = chosen[name] - chosen["metric"]
            print(f"  {name:<22}" + " ".join(f"{v:+.4f}" for v in dd)
                  + f"   mean {dd.mean():+.4f} ± {dd.std() / np.sqrt(len(dd)):.4f}")
    if ladder_w:
        lt = args.tau0 * 2.0 ** (np.arange(16) / 2.0)
        print("\nLearned ladder weights (mean over seeds):")
        print(f"{'τ':<24}" + "".join(f"{t:>7.3f}" for t in lt))
        for name, w in ladder_w.items():
            print(f"{name:<24}" + "".join(f"{v:>7.3f}" for v in np.mean(w, 0)))
    if "log learned" in val:
      print("\n'log learned' weights (τ, 2τ) at the chosen τ, per seed: " + "  ".join(
        "(" + ", ".join(f"{w:+.2f}" for w in
                        extra[s][min(val["log learned"][s], key=val["log learned"][s].get)]) + ")"
        for s in range(args.seeds)))
    print("\nTest bits by temperature (mean over seeds):")
    print(f"{'τ':<22}" + "".join(f"{t:>8.4f}" for t in taus))
    for name in val:
        if name != "logistic regression" and taus[0] in test[name][0]:
            print(f"{name:<22}" + "".join(
                f"{np.mean([test[name][s][t] for s in range(args.seeds)]):>8.3f}" for t in taus))


if __name__ == "__main__":
    main()
