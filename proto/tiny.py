"""Very few key-value pairs (2 to 100): every training sample is a key."""
import sys
import numpy as np, torch
import data, models, pointwise as pw
torch.set_num_threads(2)
sizes = [2, 5, 10, 20, 50, 100]
seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
CK = (300, 5000)
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()
P = dict(ladder=False, per_point=True, smooth=100.0)
V = [("nothing learned (τ=1)", dict(ladder=False, learn_metric=False, steps=1)),
     ("one global temperature (2 params)", dict(ladder=False, iso=True)),
     ("metric + one temperature (9 params)", dict(ladder=False)),
     ("per-sample temps, self λ=100", dict(P, smooth_mode="self")),
     ("per-sample temps, fixed→self 1000", dict(P, smooth_mode="fixed_then_self",
                                               switch_at=600 / CK[-1], smooth_self=1000.0))]
res = {(name, n, c): [] for name, _ in V for n in sizes for c in CK}
pri = {n: [] for n in sizes}
for n in sizes:
    for s in seeds:
        xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        z, zt = (xtr - mu) / sd, (xte - mu) / sd
        pri[n].append(models.prior_bits(ytr, yte, 5).mean() - bayes)
        for name, kw in V:
            if kw.get("steps") == 1:
                m = pw.fit(z, ytr, 5, seed=s, **kw)
                e = pw.bits(m, zt, yte).mean() - bayes
                for c in CK:
                    res[(name, n, c)].append(e)
                continue
            def cb(step, m, tb, name=name):
                with torch.no_grad():
                    res[(name, n, step)].append(pw.bits(m, zt, yte).mean() - bayes)
            pw.fit(z, ytr, 5, seed=s, steps=CK[-1], checkpoints=CK, on_checkpoint=cb, **kw)
    print(f"n={n} done", flush=True)

fmt = lambda v: f"{np.mean(v):.3f}±{np.std(v) / np.sqrt(len(v)):.3f}"
head = f"{'':<38}" + "".join(f"{'n=' + str(n):>13}" for n in sizes)
print(f"\nTest excess bits/label over the Bayes floor ({bayes:.3f}); mean ± standard error "
      f"over {len(list(seeds))} training sets")
print(head)
print(f"{'class frequencies only':<38}" + "".join(f"{fmt(pri[n]):>13}" for n in sizes))
for c in CK:
    print(f"-- after {c} training steps")
    for name, _ in V:
        print(f"{name:<38}" + "".join(f"{fmt(res[(name, n, c)]):>13}" for n in sizes))
