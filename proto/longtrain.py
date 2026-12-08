"""Long training with few key-value pairs: does the test score hold up?

    python3 longtrain.py 300 0 1 2
"""
import sys, time
import numpy as np, torch
import data, pointwise as pw
torch.set_num_threads(2)
n = int(sys.argv[1]); seeds = [int(a) for a in sys.argv[2:]] or [0]
CK = (300, 600, 1200, 2500, 5000, 10000)
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()
P = dict(ladder=False, per_point=True)
V = [("one shared temperature", dict(ladder=False)),
     ("per-sample, no regularization", dict(P)),
     ("per-sample, fixed λ=10", dict(P, smooth=10.0)),
     ("per-sample, fixed λ=100", dict(P, smooth=100.0)),
     ("per-sample, fixed λ=1000", dict(P, smooth=1000.0)),
     ("per-sample, self λ=100", dict(P, smooth=100.0, smooth_mode="self")),
     ("per-sample, fixed 100 → self 100", dict(P, smooth=100.0, smooth_mode="fixed_then_self",
                                               switch_at=600 / CK[-1])),
     ("per-sample, fixed 100 → self 1000", dict(P, smooth=100.0, smooth_mode="fixed_then_self",
                                                switch_at=600 / CK[-1], smooth_self=1000.0))]
print(f"n={n} key-value pairs; test excess bits/label (train leave-one-out bits) at step:")
print(f"{'':<36}" + "".join(f"{c:>16}" for c in CK))
allres = {name: [] for name, _ in V}
for s in seeds:
    xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
    mu, sd = xtr.mean(0), xtr.std(0)
    z, zt = (xtr - mu) / sd, (xte - mu) / sd
    for name, kw in V:
        row = []
        def cb(step, m, train_bits):
            with torch.no_grad():
                row.append((pw.bits(m, zt, yte).mean() - bayes, train_bits))
        pw.fit(z, ytr, 5, seed=s, steps=CK[-1], checkpoints=CK, on_checkpoint=cb, **kw)
        allres[name].append([r[0] for r in row])
        print(f"seed {s} {name:<29}" + "".join(f"{e:>8.4f} ({t:.3f})" for e, t in row), flush=True)
print(f"\nmean test excess over {len(seeds)} seeds:")
for name, _ in V:
    print(f"{name:<36}" + "".join(f"{v:>16.4f}" for v in np.mean(allres[name], 0)))
