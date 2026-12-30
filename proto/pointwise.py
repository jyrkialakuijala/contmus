"""One key–value pair per training point; only the temperature mixture is learned.

Keys are the training inputs themselves, values are their labels. Nothing is
placed or fitted except:
    s      per-dimension metric scale            (D parameters)
    c      signed weights over L temperatures     (L parameters, Σ c = 1)
    a      strength of the backoff to the prior   (1 parameter)

    d_i(x)   = ‖s ⊙ (x − x_i)‖²
    p_j(y|x) = (Σ_i e^{−d_i/τ_j}·[y_i = y] + a·π_y) / (Σ_i e^{−d_i/τ_j} + a)
    p(y|x)   = Σ_j c_j · p_j(y|x)            clamped at ε and renormalized

With a → 0 each level is exactly a softmax over the keys. Training minimizes
leave-one-out bits (a training point never reads its own key), with the
temperature weights on a 10× slower learning rate and an optional penalty on
the sum of squares of the negative weights.

    python3 pointwise.py --sizes 300 1000 3000 10000 --seeds 2
"""

import argparse
import time

import numpy as np
import torch

import data
import models  # noqa: F401  (sets float64)

LOG2 = np.log(2.0)


class Pointwise(torch.nn.Module):
    def __init__(self, x, y, n_classes, levels=16, tau0=0.25, signed=True, ladder=True,
                 learn_metric=True, per_point=False, iso=False, norm_metric=False,
                 fixed_taus=None, fixed_weights=None, mix_space="prob",
                 base_tau=1.0):
        super().__init__()
        # base_tau: the ladder starts with all weight on the level nearest to it
        # mix_space: "prob" mixes the levels linearly in probability (clamped and
        # renormalized); "log" mixes log-probabilities and renormalizes, which is
        # always a valid distribution: p ∝ Π_j p_j^c_j
        self.mix_space = mix_space
        # fixed_taus / fixed_weights: a hand-set temperature mix (not trained),
        # e.g. taus (τ, 4τ) with weights (+1.25, −0.25)
        # fixed_taus without fixed_weights: the temperatures are fixed and the
        # signed weights are learned, starting from the first temperature alone
        if fixed_taus is not None:
            levels, ladder, signed = len(fixed_taus), fixed_weights is None, True
        self.c_fixed = None if fixed_weights is None else torch.tensor(fixed_weights).double()
        # norm_metric=True: scales are normalized to mean(s²)=1, so the metric
        # only says which dimensions matter and the temperature keeps its meaning
        self.norm_metric = norm_metric
        self.X = torch.tensor(x)
        self.Y = torch.nn.functional.one_hot(torch.tensor(y), n_classes).double()
        prior = (np.bincount(y, minlength=n_classes) + 1.0) / (len(y) + n_classes)
        self.register_buffer("prior", torch.tensor(prior))
        self.register_buffer("taus", tau0 * 2.0 ** (torch.arange(levels) / 2.0))
        # learn_metric=False: nothing but temperatures is learned (metric and
        # backoff strength stay fixed)
        # iso=True: one scale shared by all dimensions (a single global temperature)
        self.log_scale = torch.nn.Parameter(torch.zeros(1 if iso else x.shape[1]),
                                            requires_grad=learn_metric)
        self.log_a = torch.nn.Parameter(torch.tensor(-2.0), requires_grad=learn_metric)
        # per_point=True: every stored sample i has its own temperature factor t_i,
        # so its levels are t_i·τ_j; weights carry the Gaussian normalizer t_i^(−γ)
        self.per_point = per_point
        self.log_t = torch.nn.Parameter(torch.zeros(len(y)), requires_grad=per_point)
        self.gamma = torch.nn.Parameter(torch.tensor(x.shape[1] / 2.0), requires_grad=per_point)
        base = int(torch.argmin((self.taus - base_tau).abs()))
        u = torch.zeros(levels)
        u[base] = 1.0 if signed else 4.0
        self.u = torch.nn.Parameter(u, requires_grad=ladder)   # ladder=False: one temperature
        self.signed, self.L = signed, levels
        if fixed_taus is not None:
            self.taus = torch.tensor(fixed_taus).double()
            with torch.no_grad():
                self.u.zero_()
                self.u[0] = 1.0

    def scale(self):
        s = torch.exp(self.log_scale)
        return s / torch.sqrt((s * s).mean()) if self.norm_metric else s

    def smooth_penalty(self, idx, tau_reg=1.0, self_temp=False):
        """Mean squared difference between each sample's log-temperature and a
        softmax-weighted average of the other samples' log-temperatures: keeps
        the per-sample temperatures continuous over key space.

        self_temp=False: weights from a fixed regularization temperature tau_reg.
        self_temp=True : weights from the model's own kernel, i.e. the current
            per-sample temperatures and temperature mix (self-temperature
            regularization). The weights are treated as constants in the gradient."""
        with torch.no_grad():
            sc = self.scale()
            q, k = self.X[idx] * sc, self.X * sc
            d = ((q * q).sum(1)[:, None] + (k * k).sum(1)[None] - 2.0 * q @ k.T).clamp_min(0.0)
            if self_temp:
                c = self.level_weights()
                t = torch.exp(self.log_t)[None]
                w = 0.0
                for j in range(self.L):
                    if float(c[j]) != 0.0:
                        w = w + c[j] * torch.exp(-d / (self.taus[j] * t)
                                                 - self.gamma * self.log_t[None])
                w = w.clamp_min(0.0)
                w[torch.arange(len(idx)), idx] = 0.0
                w = w / (w.sum(1, keepdim=True) + 1e-30)
            else:
                d[torch.arange(len(idx)), idx] = float("inf")
                w = torch.softmax(-d / tau_reg, dim=1)
        return ((self.log_t[idx] - w @ self.log_t) ** 2).mean()

    def level_weights(self):
        if self.c_fixed is not None:
            return self.c_fixed
        if self.signed:
            return 1.0 / self.L + self.u - self.u.mean()
        return torch.softmax(self.u, 0)

    def forward(self, xq, self_idx=None):
        """self_idx: positions of the queries among the keys (leave-one-out)."""
        s = self.scale()
        q, k = xq * s, self.X * s
        d = ((q * q).sum(1)[:, None] + (k * k).sum(1)[None] - 2.0 * q @ k.T).clamp_min(0.0)
        mask = None
        if self_idx is not None:   # leave-one-out: a query never reads its own key
            mask = torch.ones_like(d)
            mask[torch.arange(len(xq)), self_idx] = 0.0
        a = torch.exp(self.log_a)
        c = self.level_weights()
        p = 0.0
        t = torch.exp(self.log_t)[None]                                  # (1, N)
        for j in range(self.L):
            if not self.u.requires_grad and float(c[j]) == 0.0:
                continue
            if self.per_point:
                k = torch.exp(-d / (self.taus[j] * t) - self.gamma * self.log_t[None])
            else:
                k = torch.exp(-d / self.taus[j])
            if mask is not None:
                k = k * mask
            pj = (k @ self.Y + a * self.prior) / (k.sum(1, keepdim=True) + a)
            p = p + c[j] * (torch.log(pj) if self.mix_space == "log" else pj)
        if self.mix_space == "log":
            return torch.softmax(p, dim=1)
        p = p.clamp_min(1e-6 if self.signed else 1e-12)
        return p / p.sum(1, keepdim=True)


def fit(x, y, n_classes, signed=True, ladder=True, steps=600, lr=0.05,
        temp_lr_scale=0.1, neg_penalty=0.0, batch=None, seed=0,
        learn_metric=True, per_point=False, sigma=1.0, smooth=0.0, tau_reg=1.0,
        smooth_mode="fixed", switch_at=0.5, smooth_self=None,
        checkpoints=(), on_checkpoint=None, iso=False, norm_metric=False,
        levels=16, tau0=0.25, cosine=False, fixed_taus=None, fixed_weights=None,
        mix_space="prob", base_tau=1.0):
    """smooth_mode: "fixed" (regularization temperature tau_reg), "self" (the
    model's own temperatures), or "fixed_then_self" (fixed for the first
    switch_at fraction of the steps, then self, with strength smooth_self)."""
    torch.manual_seed(seed)
    m = Pointwise(x, y, n_classes, levels=levels, tau0=tau0, signed=signed, ladder=ladder,
                  learn_metric=learn_metric, per_point=per_point, iso=iso,
                  norm_metric=norm_metric, fixed_taus=fixed_taus,
                  fixed_weights=fixed_weights, mix_space=mix_space,
                  base_tau=base_tau)
    n = len(y)
    batch = batch or min(n, max(128, 2_500_000 // n))   # keep batch × n bounded
    groups = []
    if learn_metric:
        groups.append({"params": [m.log_scale, m.log_a], "lr": lr})
    temps = ([m.u] if m.u.requires_grad else []) + ([m.log_t, m.gamma] if per_point else [])
    if temps:
        groups.append({"params": temps, "lr": lr * temp_lr_scale})
    if not groups:          # nothing to learn: the model is just the stored data
        return m
    opt = torch.optim.Adam(groups)
    # cosine=True: every learning rate follows a cosine from its start value to 0
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps) if cosine else None
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for step in range(steps):
        idx = torch.randperm(n, generator=gen, device="cpu")[:batch].to(m.X.device)
        opt.zero_grad()
        p = m(m.X[idx], self_idx=idx)
        loss = -torch.log((p * m.Y[idx]).sum(1)).mean()
        neg = (m.level_weights().clamp_max(0.0) ** 2).sum()
        prior_t = (m.log_t ** 2).sum() / (2 * sigma ** 2 * n) if per_point else 0.0
        use_self = smooth_mode == "self" or (
            smooth_mode == "fixed_then_self" and step >= switch_at * steps)
        lam = smooth_self if (use_self and smooth_self is not None) else smooth
        sm = lam * m.smooth_penalty(idx, tau_reg, use_self) if (per_point and lam) else 0.0
        (loss + neg_penalty * neg + prior_t + sm).backward()
        opt.step()
        if sched:
            sched.step()
        if on_checkpoint and (step + 1) in checkpoints:
            on_checkpoint(step + 1, m, loss.item() / LOG2)
    return m


@torch.no_grad()
def bits(m, xte, yte, chunk=None):
    chunk = chunk or max(64, 2_500_000 // len(m.X))
    out = []
    for i in range(0, len(yte), chunk):
        p = m(torch.tensor(xte[i:i + chunk]))
        y = torch.tensor(yte[i:i + chunk])
        out.append(-torch.log2(p[torch.arange(len(y)), y]).cpu().numpy())
    return np.concatenate(out)


VARIANTS = [  # name, kwargs
    ("one temperature", dict(ladder=False)),
    ("ladder, positive", dict(signed=False)),
    ("ladder, signed", dict(signed=True)),
    ("ladder, signed, λ=1", dict(signed=True, neg_penalty=1.0)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[300, 1000, 3000, 10000])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=20000)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    prob = data.make_problem(seed=0)
    xte, yte = prob.sample(np.random.default_rng(10_000), args.n_test)
    bayes = prob.bayes_bits(xte, yte).mean()
    res = {v[0]: {n: [] for n in args.sizes} for v in VARIANTS}
    info = {v[0]: {} for v in VARIANTS}

    for n in args.sizes:
        for s in range(args.seeds):
            t0 = time.time()
            xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
            mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
            z, zt = (xtr - mu) / sd, (xte - mu) / sd
            for name, kw in VARIANTS:
                m = fit(z, ytr, prob.n_classes, seed=s, **kw)
                res[name][n].append(bits(m, zt, yte).mean() - bayes)
                info[name].setdefault(n, []).append(
                    (m.level_weights().detach().cpu().numpy(),
                     np.exp(m.log_scale.detach().cpu().numpy()), m.log_a.exp().item()))
            print(f"  n={n:<6} seed={s} done in {time.time() - t0:6.1f}s", flush=True)

    head = f"{'one key per data point':<24}" + "".join(f"{'n=' + str(n):>14}" for n in args.sizes)
    print(f"\nExcess bits/label over the Bayes floor ({bayes:.4f}), mean±std over seeds\n")
    print(head)
    print("-" * len(head))
    for name, _ in VARIANTS:
        print(f"{name:<24}" + "".join(
            f"{np.mean(res[name][n]):.4f}±{np.std(res[name][n]):.3f}".rjust(14)
            for n in args.sizes))

    n = args.sizes[-1]
    taus = Pointwise(z[:2], ytr[:2], prob.n_classes).taus.cpu().numpy()
    print(f"\nLearned temperature weights at n={n} (mean over seeds):")
    print(f"{'tau':<22}" + "".join(f"{t:7.2f}" for t in taus))
    for name, _ in VARIANTS[1:]:
        print(f"{name:<22}" + "".join(
            f"{v:7.3f}" for v in np.mean([i[0] for i in info[name][n]], 0)))
    print(f"\nLearned metric scale at n={n} (dims 0..{prob.d_info - 1} informative):")
    for name, _ in VARIANTS:
        print(f"{name:<22}" + " ".join(
            f"{v:5.2f}" for v in np.mean([i[1] for i in info[name][n]], 0))
            + f"   a={np.mean([i[2] for i in info[name][n]]):.3f}")


if __name__ == "__main__":
    main()
