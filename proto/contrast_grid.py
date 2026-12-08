"""Fixed contrast: p = (1+m)·p(τ_low) − m·p(τ_high), e.g. +1.25 / −0.25.

Every training sample is a key-value pair. For each (τ_low, ratio, m) the
relative metric and backoff are trained (300 steps, cosine annealing); the
temperatures and the mix are fixed. Reports the best setting on the test set
for each contrast amount m.

    python3 contrast_grid.py 100 300 --seeds 5
"""
import argparse
import numpy as np, torch
import data, pointwise as pw
ap = argparse.ArgumentParser()
ap.add_argument("sizes", type=int, nargs="+")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--lo", type=int, default=0)      # first / last low-temperature level
ap.add_argument("--hi", type=int, default=16)
args = ap.parse_args()
torch.set_num_threads(2)
taus = (0.25 * 2.0 ** (np.arange(16) / 2.0))[args.lo:args.hi]
RATIOS, MS = (2.0, 4.0, 16.0), (0.125, 0.25, 0.5)
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()
for n in args.sizes:
    res = {}
    for s in range(args.seeds):
        xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        z, zt = (xtr - mu) / sd, (xte - mu) / sd
        def run(ft, fw):
            m = pw.fit(z, ytr, 5, norm_metric=True, steps=300, seed=s, cosine=True,
                       fixed_taus=ft, fixed_weights=fw)
            return pw.bits(m, zt, yte).mean() - bayes
        for t in taus:
            res.setdefault((0.0, 1.0, t), []).append(run([t], [1.0]))
            for r in RATIOS:
                for mm in MS:
                    res.setdefault((mm, r, t), []).append(run([t, r * t], [1 + mm, -mm]))
    mean = {k: np.mean(v) for k, v in res.items()}
    print(f"\nn={n} ({args.seeds} training sets): best setting on the test set per contrast amount")
    k0 = min((k for k in mean if k[0] == 0.0), key=mean.get)
    print(f"  no contrast  (+1.00)           τ={k0[2]:<6.2f}            excess {mean[k0]:.4f}")
    for mm in MS:
        kb = min((k for k in mean if k[0] == mm), key=mean.get)
        print(f"  +{1 + mm:.3f} / −{mm:.3f}             τ_low={kb[2]:<6.2f} ratio {kb[1]:>4.0f}  "
              f"excess {mean[kb]:.4f}   ({mean[kb] - mean[k0]:+.4f} vs no contrast)")
    print("  +1.25 / −0.25 by ratio: " + "  ".join(
        f"×{r:.0f}: {min(mean[(0.25, r, t)] for t in taus):.4f}" for r in RATIOS), flush=True)
