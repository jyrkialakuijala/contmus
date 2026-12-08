"""Temperature ladder (16 levels, ×√2 each) vs the two-temperature models.

    python3 run_ladder.py --sizes 1000 3000 10000 --seeds 2
"""

import argparse
import time

import numpy as np

import data
import ladder
import models
from run import n_keys_for

VARIANTS = [  # name, signed, local
    ("ladder global +", False, False),
    ("ladder global ±", True, False),
    ("ladder per-key +", False, True),
    ("ladder per-key ±", True, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[300, 1000, 3000, 10000])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=20000)
    ap.add_argument("--max-keys", type=int, default=64)
    args = ap.parse_args()

    prob = data.make_problem(seed=0)
    xte, yte = prob.sample(np.random.default_rng(10_000), args.n_test)
    bayes = prob.bayes_bits(xte, yte).mean()
    C = prob.n_classes
    names = ["single softmax", "two temps, same model"] + [v[0] for v in VARIANTS]
    res = {m: {n: [] for n in args.sizes} for m in names}
    lvl = {v[0]: {n: [] for n in args.sizes} for v in VARIANTS}
    taus = None

    for n in args.sizes:
        K = n_keys_for(n, args.max_keys)
        for s in range(args.seeds):
            t0 = time.time()
            xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
            mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
            z, zt = (xtr - mu) / sd, (xte - mu) / sd
            m = models.fit_kv(z, ytr, C, K, contrast=False, seed=s)
            res["single softmax"][n].append(models.kv_bits(m, zt, yte)[0].mean() - bayes)
            m = models.fit_kv(z, ytr, C, K, contrast=True, seed=s, blur_values="shared")
            res["two temps, same model"][n].append(
                models.kv_bits(m, zt, yte)[0].mean() - bayes)
            for name, signed, local in VARIANTS:
                m = ladder.fit_ladder(z, ytr, C, K, signed, local, seed=s)
                bits, lw = ladder.ladder_bits(m, zt, yte)
                res[name][n].append(bits.mean() - bayes)
                ckey = m.key_level_weights().detach().numpy()
                lvl[name][n].append((lw.mean(0), ckey.std(0), (lw < 0).mean()))
                taus = m.taus.numpy()
            print(f"  n={n:<6} seed={s} K={K} done in {time.time() - t0:6.1f}s", flush=True)

    head = f"{'model':<24}" + "".join(f"{'n=' + str(n):>14}" for n in args.sizes)
    print(f"\nExcess bits/label over the Bayes floor ({bayes:.4f}), mean±std over seeds\n")
    print(head)
    print("-" * len(head))
    for m in names:
        print(f"{m:<24}" + "".join(
            f"{np.mean(res[m][n]):.4f}±{np.std(res[m][n]):.3f}".rjust(14)
            for n in args.sizes))

    n = args.sizes[-1]
    print(f"\nMean weight per temperature level on test queries, n={n}:")
    print(f"{'tau':<18}" + "".join(f"{t:7.2f}" for t in taus))
    for name, _, _ in VARIANTS:
        w = np.mean([l[0] for l in lvl[name][n]], 0)
        print(f"{name:<18}" + "".join(f"{v:7.3f}" for v in w))
    print("\nSpread of the per-key level weights across keys (std), and share of "
          "negative query weights:")
    for name, _, local in VARIANTS:
        sd = np.mean([l[1] for l in lvl[name][n]], 0)
        neg = np.mean([l[2] for l in lvl[name][n]])
        print(f"{name:<18}" + "".join(f"{v:7.3f}" for v in sd) + f"   neg {neg:.1%}")


if __name__ == "__main__":
    main()
