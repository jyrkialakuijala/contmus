"""All training samples copied into the model; only temperatures are learned."""
import sys, time
import numpy as np, torch
import data, pointwise as pw
torch.set_num_threads(3)
sizes = [int(a) for a in sys.argv[1:]] or [1000, 3000]
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()
V = [
 ("nothing learned (τ=1)",              dict(ladder=False, learn_metric=False, steps=1)),
 ("16 temp weights only",               dict(learn_metric=False, neg_penalty=1.0)),
 ("per-sample temperature only",        dict(ladder=False, learn_metric=False, per_point=True)),
 ("per-sample temp + 16 weights",       dict(learn_metric=False, per_point=True, neg_penalty=1.0)),
 ("metric + one temperature",           dict(ladder=False)),
 ("metric + per-sample temperature",    dict(ladder=False, per_point=True)),
]
for n in sizes:
    for s in (0, 1):
        xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
        mu, sd = xtr.mean(0), xtr.std(0)
        z, zt = (xtr - mu) / sd, (xte - mu) / sd
        for name, kw in V:
            t0 = time.time()
            m = pw.fit(z, ytr, 5, seed=s, **kw)
            e = pw.bits(m, zt, yte).mean() - bayes
            extra = ""
            if m.per_point:
                t = np.exp(m.log_t.detach().numpy())
                extra = (f"  t_i p10/50/90 {np.percentile(t,10):.2f}/{np.percentile(t,50):.2f}/"
                         f"{np.percentile(t,90):.2f}  γ={m.gamma.item():.2f}")
            if m.u.requires_grad:
                w = m.level_weights().detach().numpy(); top = np.argsort(-np.abs(w))[:3]
                extra += "  levels " + " ".join(f"τ{m.taus[j]:.2f}:{w[j]:+.2f}" for j in sorted(top))
            print(f"n={n} seed={s} {name:<32} excess {e:.4f}  ({time.time()-t0:.0f}s){extra}",
                  flush=True)
