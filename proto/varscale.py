"""Does a second temperature help when density varies strongly across the input?

Two problems: the standard one, and a "varscale" one in which every mixture
component's width is multiplied by its own factor, log-uniform in
[0.15, 2.5], so tight dense clusters sit next to broad sparse ones and the
best kernel width differs from region to region.

Stored-sample model (pointwise.py), metric normalized, 300 steps with cosine
annealing. For every temperature on a grid:
    single     one temperature τ
    contrast   +1.25·p(τ) − 0.25·p(2τ)
    per-sample one temperature factor per stored sample, smoothness λ=100
               (every second grid level)

Settings are chosen on a validation split: 25 % of the training set is held
out, the model stores and trains on the other 75 %, and the temperature with
the fewest validation bits is used. The test set is used only for reporting.
The oracle (best temperature on the test set) is printed next to it.

    python3 varscale.py varscale 300 --seeds 5
"""
import argparse
import time

import numpy as np
import torch

import data
import pointwise as pw


def make_varscale(seed=0, lo=0.15, hi=2.5):
    prob = data.make_problem(seed)
    rng = np.random.default_rng(seed + 777)
    seen = set()
    for mix in prob.mixtures:
        for _, comp in mix:          # bank components are shared objects
            if id(comp) not in seen:
                seen.add(id(comp))
                comp.scales = comp.scales * np.exp(rng.uniform(np.log(lo), np.log(hi)))
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem", choices=["standard", "varscale"])
    ap.add_argument("sizes", type=int, nargs="+")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--no-per-sample", action="store_true")
    ap.add_argument("--device", default="cpu")   # "cuda" to run on the GPU
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_device(args.device)

    prob = data.make_problem(0) if args.problem == "standard" else make_varscale(0)
    xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
    bayes = prob.bayes_bits(xte, yte).mean()
    taus = 0.25 * 2.0 ** (np.arange(args.levels) / 2.0)
    print(f"problem={args.problem}  Bayes floor {bayes:.4f} bits/label", flush=True)

    def variants(t, j):
        common = dict(norm_metric=True, steps=300, cosine=True)
        v = [("single", dict(common, fixed_taus=[t], fixed_weights=[1.0])),
             ("contrast +1.25/-0.25 x2",
              dict(common, fixed_taus=[t, 2 * t], fixed_weights=[1.25, -0.25]))]
        if j % 2 == 0 and not args.no_per_sample:
            v.append(("per-sample temp", dict(common, ladder=False, levels=1, tau0=float(t),
                                              per_point=True, smooth=100.0)))
        return v

    for n in args.sizes:
        val, test = {}, {}        # name -> seed -> {tau: bits}
        for s in range(args.seeds):
            t0 = time.time()
            xtr, ytr = prob.sample(np.random.default_rng(500_000 + 1000 * n + s), n)
            perm = np.random.default_rng(900_000 + s).permutation(n)
            nv = n // 4
            iv, it = perm[:nv], perm[nv:]
            mu, sd = xtr[it].mean(0), xtr[it].std(0) + 1e-6
            z, zv, zt = (xtr[it] - mu) / sd, (xtr[iv] - mu) / sd, (xte - mu) / sd
            for j, t in enumerate(taus):
                for name, kw in variants(float(t), j):
                    m = pw.fit(z, ytr[it], prob.n_classes, seed=s, **kw)
                    val.setdefault(name, {}).setdefault(s, {})[float(t)] = \
                        pw.bits(m, zv, ytr[iv]).mean()
                    test.setdefault(name, {}).setdefault(s, {})[float(t)] = \
                        pw.bits(m, zt, yte).mean() - bayes
            print(f"  n={n} seed={s} done in {time.time() - t0:.0f}s", flush=True)

        print(f"\n{args.problem}, n={n} ({n - n // 4} stored + {n // 4} validation), "
              f"{args.seeds} training sets: excess bits/label over the Bayes floor")
        chosen = {}
        for name in val:
            sel, tsel = [], []
            for s in range(args.seeds):
                tb = min(val[name][s], key=val[name][s].get)
                sel.append(test[name][s][tb]); tsel.append(tb)
            chosen[name] = np.array(sel)
            grid = sorted(test[name][0])
            mean = {t: np.mean([test[name][s][t] for s in range(args.seeds)]) for t in grid}
            to = min(mean, key=mean.get)
            print(f"  {name:<26} chosen on validation {np.mean(sel):.4f} ± "
                  f"{np.std(sel) / np.sqrt(len(sel)):.4f} (τ: "
                  + " ".join(f"{t:.2f}" for t in tsel)
                  + f")   best on test {mean[to]:.4f} at τ={to:.2f}")
            print("      test excess by τ: " + "  ".join(f"{t:.2f}:{mean[t]:.3f}" for t in grid))
        for name in chosen:
            if name != "single":
                d = chosen[name] - chosen["single"]
                print(f"  {name} − single, per training set: "
                      + " ".join(f"{v:+.4f}" for v in d)
                      + f"   mean {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}")
        print(flush=True)


if __name__ == "__main__":
    main()
