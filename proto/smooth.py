"""Per-sample temperatures regularized to vary smoothly over key space."""
import sys, time
import numpy as np, torch
import data, pointwise as pw
torch.set_num_threads(3)
mode = "self" if sys.argv[1] == "self" else "fixed"
if mode == "self":
    sys.argv.pop(1)
n = int(sys.argv[1]); seeds = [int(a) for a in sys.argv[2:]] or [0]
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()
V = [("metric + one temperature", dict(ladder=False))]
V += [(f"per-sample temp, smooth λ={lam:g}, τreg={tr:g}",
       dict(ladder=False, per_point=True, smooth=lam, tau_reg=tr))
      for lam, tr in ((0, 1), (10, 1), (100, 1), (1000, 1), (100, 4), (1000, 4))]
if mode == "self":
    P = dict(ladder=False, per_point=True, smooth=100.0)
    V = [("metric + one temperature", dict(ladder=False)),
         ("fixed reg λ=100", dict(P)),
         ("self-temp reg λ=100 from start", dict(P, smooth_mode="self")),
         ("fixed 100 → self 100", dict(P, smooth_mode="fixed_then_self")),
         ("fixed 100 → self 10", dict(P, smooth_mode="fixed_then_self", smooth_self=10.0)),
         ("fixed 100 → self 1", dict(P, smooth_mode="fixed_then_self", smooth_self=1.0)),
         ("fixed 100 → self 10, 1800 steps", dict(P, smooth_mode="fixed_then_self",
                                                  smooth_self=10.0, steps=1800, switch_at=0.33)),
         ("fixed 100 → self 1, 1800 steps", dict(P, smooth_mode="fixed_then_self",
                                                 smooth_self=1.0, steps=1800, switch_at=0.33))]
for s in seeds:
    xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
    mu, sd = xtr.mean(0), xtr.std(0)
    z, zt = (xtr - mu) / sd, (xte - mu) / sd
    for name, kw in V:
        t0 = time.time()
        m = pw.fit(z, ytr, 5, seed=s, **kw)
        e = pw.bits(m, zt, yte).mean() - bayes
        t = np.exp(m.log_t.detach().numpy())
        print(f"n={n} seed={s} {name:<40} excess {e:.4f}  t_i p10/50/90 "
              f"{np.percentile(t,10):.2f}/{np.percentile(t,50):.2f}/{np.percentile(t,90):.2f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
