"""Why do the models stop where they do at n = 3000?

Part 1: what temperatures do the sharp/blurred and per-key models learn, in
        comparable units, and do they fall inside the 16-level ladder's range?
Part 2: which ingredient of the two-temperature model does the work:
        geometric vs linear mixing, and evidence-dependent vs constant contrast.
"""
import sys
import numpy as np
import torch
import data, models, ladder

torch.set_num_threads(4)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
seeds = [0, 1]
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()
K = min(64, max(8, round(1.5 * n ** 0.5)))
INF = slice(0, prob.d_info)


def eff(tau, scale):
    """Temperature in units of squared distance in the standardized informative
    dimensions: tau / mean(s²). Comparable across models."""
    return np.asarray(tau) / np.mean(scale[INF] ** 2)


def q(v):
    return "/".join(f"{x:.2f}" for x in np.percentile(v, [10, 50, 90]))


for s in seeds:
    xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
    mu, sd = xtr.mean(0), xtr.std(0)
    z, zt = (xtr - mu) / sd, (xte - mu) / sd
    ex = lambda m: models.kv_bits(m, zt, yte)[0].mean() - bayes
    print(f"\n===== n={n} seed={s} K={K} =====")
    print("Part 1: learned temperatures (effective = tau / mean s² on informative dims)")

    m = models.fit_kv(z, ytr, 5, K, contrast=False, seed=s)
    sc = np.exp(m.log_scale.detach().numpy())
    print(f"single softmax        excess {ex(m):.4f}  eff tau {eff(1.0, sc):.3f}  "
          f"scale {np.round(sc, 2)}")

    m = models.fit_kv(z, ytr, 5, K, contrast=True, seed=s, blur_values="shared")
    sc = np.exp(m.log_scale.detach().numpy()); tb = m.tau_blur.item()
    a = m.alpha.detach().numpy()
    print(f"two temps             excess {ex(m):.4f}  eff tau sharp {eff(1.0, sc):.3f} "
          f"blur {eff(tb, sc):.3f} (ratio {tb:.2f})  mix = {a[0]:+.2f} {a[1]:+.2f}·log(1+ev)")
    print(f"                      scale {np.round(sc, 2)}")

    m = models.fit_kv(z, ytr, 5, K, contrast=True, seed=s, blur_values="shared",
                      local=True, reset_local=True, final_steps=600)
    sc = np.exp(m.log_scale.detach().numpy())
    tl = np.exp(m.d_low.detach().numpy())
    th = tl * (1 + np.log1p(np.exp((m.blur_raw + m.d_high).detach().numpy())))
    mix = (m.alpha[0] + m.d_mix).detach().numpy()
    print(f"per-key temps+mix     excess {ex(m):.4f}  eff tau sharp p10/50/90 {q(eff(tl, sc))} "
          f"blur {q(eff(th, sc))}  ratio {q(th / tl)}  mix {q(mix)}")

    for name, local in (("ladder shared ± λ=1", False), ("ladder per-key ± λ=1", True)):
        m = ladder.fit_ladder(z, ytr, 5, K, True, local, seed=s, neg_penalty=1.0)
        b, lw = ladder.ladder_bits(m, zt, yte)
        sc = np.exp(m.log_scale.detach().numpy()); et = eff(m.taus.numpy(), sc)
        w = lw.mean(0); top = np.argsort(-np.abs(w))[:4]
        print(f"{name:<21} excess {b.mean() - bayes:.4f}  ladder eff tau range "
              f"{et[0]:.3f}..{et[-1]:.2f}  main levels: "
              + ", ".join(f"{et[j]:.3f}:{w[j]:+.2f}" for j in sorted(top)))

    print("Part 2: which ingredient of the two-temperature model matters")
    for label, kw in (
        ("geometric + evidence (as run)", {}),
        ("geometric, constant mix", dict(use_evidence=False)),
        ("linear + evidence", dict(mix_space="prob")),
        ("linear, constant mix", dict(mix_space="prob", use_evidence=False)),
    ):
        m = models.fit_kv(z, ytr, 5, K, contrast=True, seed=s, blur_values="shared", **kw)
        a = m.alpha.detach().numpy()
        print(f"  {label:<30} excess {ex(m):.4f}  train {m.train_bits:.4f}  "
              f"tau_blur {m.tau_blur.item():.2f}  mix {a[0]:+.2f} {a[1]:+.2f}", flush=True)
