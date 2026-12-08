"""Temperature-ladder context model.

One set of keys and one set of counted values, read at L temperatures
τ_j = τ₀·√2^j. A first lookup interpolates, per query, a weight for every
temperature level from per-key weight vectors; the L readings are then mixed
linearly with those weights (which sum to 1).

    w^(j)_i(x) = softmax_i(−d_i(x) / τ_j)                 j = 0 … L−1
    p_j(y|x)   = Σ_i w^(j)_i(x) · P_i(y)                  same values at every level
    a(x)       = Σ_i w^(a)_i(x) · c_i                     first LUT: key → level weights
    p(y|x)     = Σ_j a_j(x) · p_j(y|x)                    Σ_j a_j = 1

    signed=False: c_i = softmax(u_i)                       a plain mixture of bandwidths
    signed=True : c_i = 1/L + u_i − mean(u_i)              weights may be negative
                  (contrastive: sharp levels can be amplified against blurred
                  ones); p is clamped at ε and renormalized.
    local=False : one weight vector shared by all keys (u_i = u₀)
    local=True  : u_i = u₀ + δ_i, with a Gaussian prior on δ_i

Values are soft counts taken at τ = 1 with Dirichlet backoff to the class
prior. Gradients train the metric, u₀, δ, the first lookup's temperature and
the Dirichlet strength; leave-one-out bits is the objective.
"""

import numpy as np
import torch

from models import LOG2, _kmeans_keys


class LadderContext(torch.nn.Module):
    def __init__(self, keys, n_classes, prior, levels=16, tau0=0.25,
                 signed=False, local=True):
        super().__init__()
        K, D = keys.shape
        self.keys = torch.nn.Parameter(torch.tensor(keys), requires_grad=False)
        self.log_scale = torch.nn.Parameter(torch.zeros(D))
        self.log_a = torch.nn.Parameter(torch.tensor(0.0))
        self.log_tau_a = torch.nn.Parameter(torch.tensor(0.0))
        self.register_buffer("taus", tau0 * 2.0 ** (torch.arange(levels) / 2.0))
        self.register_buffer("prior", torch.tensor(prior))
        base = int(torch.argmin((self.taus - 1.0).abs()))   # level with τ ≈ 1
        u0 = torch.zeros(levels)
        u0[base] = 1.0 if signed else 4.0                    # start ≈ single softmax
        self.u0 = torch.nn.Parameter(u0)
        self.delta = torch.nn.Parameter(torch.zeros(K, levels), requires_grad=local)
        self.signed, self.local, self.L = signed, local, levels
        self.sigma, self.count_scale = 1.0, 1.0

    def dist(self, x):
        s = torch.exp(self.log_scale)
        return (((x[:, None, :] - self.keys[None]) * s) ** 2).sum(-1)

    def key_level_weights(self):
        u = self.u0[None] + self.delta                       # (K, L)
        if self.signed:
            return 1.0 / self.L + u - u.mean(1, keepdim=True)
        return torch.softmax(u, dim=1)

    def level_weights(self, d_q):
        w_a = torch.softmax(-d_q / torch.exp(self.log_tau_a), dim=1)
        return w_a @ self.key_level_weights()                 # (N, L), rows sum to 1

    def penalty(self):
        return (self.delta ** 2).sum() / (2 * self.sigma ** 2) if self.local else 0.0

    def forward(self, xq, xtr, y1h, loo=False, parts=False):
        d_tr = self.dist(xtr)
        d_q = d_tr if loo else self.dist(xq)
        r = self.count_scale
        w_c = torch.softmax(-d_tr, dim=1)                     # counting at τ = 1
        counts = r * (w_c.T @ y1h)
        Nk = counts.sum(1)
        a = torch.exp(self.log_a)
        num = counts + a * self.prior
        Wq = torch.softmax(-d_q[None] / self.taus[:, None, None], dim=2)   # (L,N,K)
        if loo:
            wself = r * w_c
            A = Wq / (Nk[None] - wself + a)[None]
            P = A @ num - y1h[None] * (A * wself[None]).sum(2, keepdim=True)
        else:
            P = Wq @ (num / (Nk + a)[:, None])                # (L,N,C)
        lw = self.level_weights(d_q)                          # (N,L)
        p = torch.einsum("nl,lnc->nc", lw, P)
        if self.signed:
            p = p.clamp_min(1e-6)
            p = p / p.sum(1, keepdim=True)
        else:
            p = p.clamp_min(1e-12)
        return (p, lw) if parts else p


def fit_ladder(xtr, ytr, n_classes, n_keys, signed, local, seed=0, steps=200,
               final_steps=400, lr=0.05, rounds=3, max_fit=20000, levels=16,
               temp_lr_scale=0.1, neg_penalty=0.0):
    """temp_lr_scale: learning rate of the temperature parameters (level weights
    u₀, δ and the first lookup's temperature) relative to all other parameters.
    neg_penalty: λ in  λ · mean_x Σ_j min(a_j(x), 0)²  added to the loss: the sum
    of squares of the negative level weights, so contrast must pay for itself."""
    torch.manual_seed(seed)
    prior = (np.bincount(ytr, minlength=n_classes) + 1.0) / (len(ytr) + n_classes)
    model = LadderContext(_kmeans_keys(xtr, n_keys, seed), n_classes, prior,
                          levels=levels, signed=signed, local=local)
    X = torch.tensor(xtr)
    Y = torch.nn.functional.one_hot(torch.tensor(ytr), n_classes).double()
    for r in range(rounds):
        if r > 0:  # re-place keys in the learned metric; per-key weights restart
            s = np.exp(model.log_scale.detach().numpy())
            with torch.no_grad():
                model.keys.copy_(torch.tensor(_kmeans_keys(xtr * s, n_keys, seed) / s))
                model.delta.zero_()
        temp = [p for p in (model.u0, model.delta, model.log_tau_a) if p.requires_grad]
        rest = [model.log_scale, model.log_a]
        opt = torch.optim.Adam([{"params": rest, "lr": lr},
                                {"params": temp, "lr": lr * temp_lr_scale}])
        gen = torch.Generator().manual_seed(seed + r)
        for _ in range(final_steps if r == rounds - 1 else steps):
            opt.zero_grad()
            if len(ytr) > max_fit:
                idx = torch.randperm(len(ytr), generator=gen)[:max_fit]
                Xs, Ys = X[idx], Y[idx]
                model.count_scale = len(ytr) / max_fit
            else:
                Xs, Ys = X, Y
            p, lw = model(Xs, Xs, Ys, loo=True, parts=True)
            model.count_scale = 1.0
            loss = -(torch.log((p * Ys).sum(1))).mean()
            neg = (lw.clamp_max(0.0) ** 2).sum(1).mean()
            (loss + model.penalty() / len(ytr) + neg_penalty * neg).backward()
            opt.step()
    model.train_bits = loss.item() / LOG2
    model.X, model.Y = X, Y
    return model


@torch.no_grad()
def ladder_bits(model, xte, yte, chunk=5000):
    bits, lws = [], []
    for i in range(0, len(yte), chunk):
        p, lw = model(torch.tensor(xte[i:i + chunk]), model.X, model.Y, parts=True)
        y = torch.tensor(yte[i:i + chunk])
        bits.append(-torch.log2(p[torch.arange(len(y)), y]).numpy())
        lws.append(lw.numpy())
    return np.concatenate(bits), np.concatenate(lws)
