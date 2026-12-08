"""Train the stored-sample model once per fixed temperature and report which
temperature works best on the test set.

Per temperature, the trained parameters are the relative per-dimension metric
(normalized to mean s² = 1, so it cannot absorb the temperature) and the
backoff strength. The temperature itself is not trained.

    python3 temp_grid.py 10 20 30 --seeds 5
"""
import argparse
import numpy as np, torch
import data, pointwise as pw
ap = argparse.ArgumentParser()
ap.add_argument("sizes", type=int, nargs="+")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--cosine", action="store_true")
args = ap.parse_args()
torch.set_num_threads(2)
taus = 0.25 * 2.0 ** (np.arange(16) / 2.0)           # 0.25 … 45, ×√2 each
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()
for n in args.sizes:
    test = np.zeros((args.seeds, len(taus))); train = np.zeros_like(test)
    for s in range(args.seeds):
        xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        z, zt = (xtr - mu) / sd, (xte - mu) / sd
        for j, t in enumerate(taus):
            last = {}
            m = pw.fit(z, ytr, 5, ladder=False, levels=1, tau0=float(t), norm_metric=True,
                       steps=args.steps, seed=s, cosine=args.cosine, checkpoints=(args.steps,),
                       on_checkpoint=lambda st, mm, tb: last.update(tb=tb))
            test[s, j] = pw.bits(m, zt, yte).mean() - bayes
            train[s, j] = last["tb"]
    mt, tr = test.mean(0), train.mean(0)
    jb, jl = mt.argmin(), tr.argmin()
    print(f"\nn={n}  ({args.seeds} training sets)   best on test: τ={taus[jb]:.2f} "
          f"(excess {mt[jb]:.3f});  lowest training loss: τ={taus[jl]:.2f} "
          f"(test excess {mt[jl]:.3f})")
    print("  τ          " + "".join(f"{t:7.2f}" for t in taus))
    print("  test excess" + "".join(f"{v:7.3f}" for v in mt))
    print("  train bits " + "".join(f"{v:7.3f}" for v in tr), flush=True)
