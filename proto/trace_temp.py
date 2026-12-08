"""Best single global temperature as a function of the number of stored samples.

Every training sample is a key-value pair; no metric is learned (all 8
standardized dimensions weigh the same); backoff strength a is fixed.
For each temperature on a grid we measure test bits directly (the oracle
choice) and the leave-one-out bits on the training set (what training sees).
"""
import numpy as np
import data

A = np.exp(-2.0)
sizes = [2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 200, 300]
taus = 0.25 * 2.0 ** (np.arange(25) / 2.0)          # 0.25 … 1024
SEEDS = 20
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()


def sqd(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T, 0)


def bits(d, Y, prior, y, tau, loo=False):
    k = np.exp(-d / tau)
    if loo:
        np.fill_diagonal(k, 0.0)
    p = (k @ Y + A * prior) / (k.sum(1, keepdims=True) + A)
    return -np.log2(p[np.arange(len(y)), y]).mean()


print(f"{'n':>4} {'best τ (test)':>14} {'excess there':>13} {'τ picked by LOO':>16} "
      f"{'excess there':>13} {'prior only':>11} {'excess at τ=1':>14}")
for n in sizes:
    test = np.zeros((SEEDS, len(taus))); loo = np.zeros_like(test); pri = []
    for s in range(SEEDS):
        xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        z, zt = (xtr - mu) / sd, (xte - mu) / sd
        Y = np.eye(5)[ytr]
        prior = (np.bincount(ytr, minlength=5) + 1.0) / (n + 5)
        pri.append(-np.log2(prior[yte]).mean() - bayes)
        dte, dtr = sqd(zt, z), sqd(z, z)
        for j, t in enumerate(taus):
            test[s, j] = bits(dte, Y, prior, yte, t) - bayes
            loo[s, j] = bits(dtr, Y, prior, ytr, t, loo=True)
    mean_test = test.mean(0)
    jb = mean_test.argmin()
    picks = loo.argmin(1)                                  # per training set
    picked_excess = test[np.arange(SEEDS), picks].mean()
    j1 = np.argmin(np.abs(taus - 1.0))
    print(f"{n:>4} {taus[jb]:>14.2f} {mean_test[jb]:>13.3f} "
          f"{np.exp(np.median(np.log(taus[picks]))):>16.2f} {picked_excess:>13.3f} "
          f"{np.mean(pri):>11.3f} {mean_test[j1]:>14.3f}")
