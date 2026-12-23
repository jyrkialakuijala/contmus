"""Data-efficiency comparison, in bits per label, with and without the
contrastive (sharp vs blurred) softmax context.

    python3 proto/run.py                # default sweep
    python3 proto/run.py --sizes 300 3000 --seeds 1
"""

import argparse
import time

import numpy as np

import data
import models


def n_keys_for(n, max_keys=64):
    return int(np.clip(round(1.5 * np.sqrt(n)), 8, max_keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 1000, 3000, 10000])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=20000)
    ap.add_argument("--problem-seed", type=int, default=0)
    ap.add_argument("--max-keys", type=int, default=64)
    ap.add_argument("--methods", nargs="+", default=None,
                    help="subset of: hard-kmeans mlp knn gbm soft contrast shared local")
    args = ap.parse_args()

    prob = data.make_problem(seed=args.problem_seed)
    xte, yte = prob.sample(np.random.default_rng(10_000), args.n_test)
    bayes = prob.bayes_bits(xte, yte).mean()
    C = prob.n_classes
    print(f"problem: {C} classes, {prob.d_info} informative + {prob.d_noise} noise dims, "
          f"label noise {prob.label_noise:.0%}")
    for c, mix in enumerate(prob.mixtures):
        fams = ", ".join(f"{cmp.family}:{w:.2f}" for w, cmp in mix)
        print(f"  class {c} (prior {prob.priors[c]:.2f}): {fams}")
    print(f"Bayes floor H(Y|X) = {bayes:.4f} bits/label   "
          f"prior entropy = {-(prob.priors * np.log2(prob.priors)).sum():.4f}\n")

    groups = {
        "hard-kmeans": ["hard-kmeans"], "mlp": ["mlp"], "knn": ["knn"], "gbm": ["gbm"],
        "soft": ["kv-soft", "kv-soft-hard"],
        "contrast": ["kv-contrast", "kv-contrast-hard"],
        "shared": ["kv-shared", "kv-shared-hard"],
        "local": ["kv-local", "kv-local-hard"],
    }
    chosen = args.methods or list(groups)
    methods = ["prior"] + [m for g in chosen for m in groups[g]]
    results = {m: {n: [] for n in args.sizes} for m in methods}
    diag = {g: {n: [] for n in args.sizes} for g in ("contrast", "shared", "local")}
    scales = {}

    def run_kv(group, ztr, ytr, zte, n, K, s, **kw):
        m = models.fit_kv(ztr, ytr, C, K, seed=s, **kw)
        bits, info = models.kv_bits(m, zte, yte)
        results[groups[group][0]][n].append(bits.mean())
        results[groups[group][1]][n].append(
            models.kv_bits(m, zte, yte, hard_sharp=True)[0].mean())
        scales.setdefault(group, {}).setdefault(n, []).append(
            np.exp(m.log_scale.detach().numpy()))
        return m, info.mean()

    for n in args.sizes:
        K = n_keys_for(n, args.max_keys)
        for s in range(args.seeds):
            t0 = time.time()
            # 1_000_000 offset keeps training seeds clear of the test seed (10_000)
            # for every size, including n=10, seed 0, which used to collide with it.
            rng = np.random.default_rng(1_000_000 + 1000 * n + s)
            xtr, ytr = prob.sample(rng, n)
            mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
            ztr, zte = (xtr - mu) / sd, (xte - mu) / sd
            results["prior"][n].append(models.prior_bits(ytr, yte, C).mean())
            if "hard-kmeans" in chosen:
                results["hard-kmeans"][n].append(
                    models.hard_kmeans_bits(ztr, ytr, zte, yte, C, K, seed=s).mean())
            if "mlp" in chosen:
                results["mlp"][n].append(
                    models.mlp_bits(ztr, ytr, zte, yte, C, seed=s).mean())
            if "knn" in chosen:
                results["knn"][n].append(
                    models.knn_bits(ztr, ytr, zte, yte, C).mean())
            if "gbm" in chosen:
                results["gbm"][n].append(
                    models.gbm_bits(ztr, ytr, zte, yte, C, seed=s).mean())
            if "soft" in chosen:
                run_kv("soft", ztr, ytr, zte, n, K, s, contrast=False)
            for g, kw in (("contrast", {}), ("shared", dict(blur_values="shared")),
                          ("local", dict(blur_values="shared", local=True))):
                if g not in chosen:
                    continue
                m, info = run_kv(g, ztr, ytr, zte, n, K, s, contrast=True, **kw)
                if g == "local":
                    t_low = np.exp(m.d_low.detach().numpy())
                    t_high = t_low * (1 + np.log1p(np.exp(
                        (m.blur_raw + m.d_high).detach().numpy())))
                    mix_k = (m.alpha[0] + m.d_mix).detach().numpy()
                    diag[g][n].append((t_low, t_high, mix_k, m.alpha[1].item(), info))
                else:
                    diag[g][n].append((m.tau_blur.item(), m.alpha.detach().numpy().copy(),
                                       info))
            print(f"  n={n:<7} seed={s} K={K:<4} done in {time.time() - t0:6.1f}s",
                  flush=True)

    # -- report -------------------------------------------------------------
    sizes = args.sizes
    head = f"{'method':<18}" + "".join(f"{'n=' + str(n):>14}" for n in sizes)
    print("\nTest bits/label (mean±std over seeds); lower is better. "
          f"Bayes floor = {bayes:.4f}\n")
    print(head)
    print("-" * len(head))
    for m in methods:
        print(f"{m:<18}" + "".join(
            f"{np.mean(results[m][n]):.4f}±{np.std(results[m][n]):.3f}".rjust(14)
            for n in sizes))
    print("\nExcess over Bayes floor (bits/label):\n")
    print(head)
    print("-" * len(head))
    for m in methods:
        print(f"{m:<18}" + "".join(
            f"{np.mean(results[m][n]) - bayes:>14.4f}" for n in sizes))

    for g, title in (("contrast", "Contrast, blur with own counts"),
                     ("shared", "Contrast, blur = same model (shared counts)")):
        if g not in chosen:
            continue
        print(f"\n{title}:")
        print(f"{'n':>8} {'tau_blur':>9} {'alpha0':>8} {'alpha1':>8} {'info bits':>10}")
        for n in sizes:
            dd = diag[g][n]
            a = np.mean([d[1] for d in dd], 0)
            print(f"{n:>8} {np.mean([d[0] for d in dd]):>9.2f} {a[0]:>8.3f} "
                  f"{a[1]:>8.3f} {np.mean([d[2] for d in dd]):>10.4f}")
    if "local" in chosen:
        print("\nPer-key local temperatures and mix (10th/50th/90th pct over keys):")
        print(f"{'n':>8} {'tau_low':>20} {'tau_high':>21} {'mix':>20} "
              f"{'alpha1':>7} {'info':>7}")
        for n in sizes:
            L = diag["local"][n]
            q = lambda i: np.mean([np.percentile(l[i], [10, 50, 90]) for l in L], 0)
            f = lambda v: "/".join(f"{x:.2f}" for x in v)
            print(f"{n:>8} {f(q(0)):>20} {f(q(1)):>21} {f(q(2)):>20} "
                  f"{np.mean([l[3] for l in L]):>7.3f} {np.mean([l[4] for l in L]):>7.3f}")
    print("  info bits = mean log2 p_sharp(y)/p_blur(y) on test: what the sharp\n"
          "  context knows beyond its blurred neighbourhood.")

    n = sizes[-1]
    print(f"\nLearned per-dimension metric scale at n={n} "
          f"(dims 0..{prob.d_info - 1} informative, rest noise):")
    for g, by_n in scales.items():
        print(f"  {g:<9}" + " ".join(f"{v:5.2f}" for v in np.mean(by_n[n], 0)))


if __name__ == "__main__":
    main()
