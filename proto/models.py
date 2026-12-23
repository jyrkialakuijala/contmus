"""Context models scored in bits.

All models predict p(y | x) for a class label y from a feature vector x.

KVContext — soft key-value context model (DESIGN.md §2c):
  w_i(x)  = softmax_i( -||s ⊙ (x - k_i)||² / τ )        learned keys k, metric s
  P_i(y)  = (n_i(y) + a·prior(y)) / (N_i + a)           soft *counts*, not weights
  p(y|x)  = Σ_i w_i(x) P_i(y)
  Only the structure (keys, metric, temperatures, a) is learned by gradient.
  Values are counted from training data. Training minimizes leave-one-out
  code length: each training point is coded with counts that exclude itself,
  so the objective is an honest estimate of bits on unseen data.

  contrast=True adds a second, blurred reading of the same context model
  (same keys and metric, temperature τ_b > τ) and combines them geometrically.
  blur_values="own": the blur counts its own values with blurred weights.
  blur_values="shared": literally the same model, values counted once with
  the sharp weights; only the temperature at read time differs.
      log p ∝ (1+α(x)) log p_sharp − α(x) log p_blur
      α(x)  = α₀ + α₁ · log(1 + evidence(x)),  evidence = Σ w_i N_i
  α > 0 amplifies what the sharp context knows beyond its neighbourhood;
  α < 0 backs off towards the blur (shrinkage). With α₀=α₁=0 it equals the
  single model, so the contrast variant can only gain on the training objective.
"""

import numpy as np
import torch
from sklearn.cluster import KMeans

torch.set_default_dtype(torch.float64)
LOG2 = np.log(2.0)


def _kmeans_keys(x, k, seed):
    if len(x) == 0:
        raise ValueError("_kmeans_keys: no points to cluster")
    k = int(min(k, len(x)))
    if k < 1:
        raise ValueError(f"_kmeans_keys: need at least 1 key, got {k}")
    return KMeans(n_clusters=k, n_init=3, random_state=seed).fit(x).cluster_centers_


class KVContext(torch.nn.Module):
    def __init__(self, keys, n_classes, prior, contrast=False, blur_values="own",
                 local=False):
        super().__init__()
        d = keys.shape[1]
        self.keys = torch.nn.Parameter(torch.tensor(keys))
        self.log_scale = torch.nn.Parameter(torch.zeros(d))
        self.log_a = torch.nn.Parameter(torch.tensor(0.0))          # Dirichlet strength
        self.contrast = contrast
        self.blur_values = blur_values  # "own": blurred counts; "shared": sharp counts
        # local=True: every key carries its own (τ_low, τ_high, mix), stored at
        # the same key position; deviations from the global values are
        # shrunk by a Gaussian prior (their description-length cost).
        self.local = local
        self.kernel_norm = True
        self.mix_space = "log"       # "log" (geometric) or "prob" (linear) mixing
        self.use_evidence = 1.0      # 0.0: contrast amount does not depend on evidence
        self.sigma = 1.0
        self.count_scale = 1.0
        K = keys.shape[0]
        self.d_low = torch.nn.Parameter(torch.zeros(K))    # log τ_low,i
        self.d_high = torch.nn.Parameter(torch.zeros(K))   # τ_high,i / τ_low,i offset
        self.d_mix = torch.nn.Parameter(torch.zeros(K))    # mix_i − α₀
        self.blur_raw = torch.nn.Parameter(torch.tensor(1.5))      # τ_b = 1 + softplus
        self.alpha = torch.nn.Parameter(torch.zeros(2))              # α₀, α₁
        self.register_buffer("prior", torch.tensor(prior))
        self.C = n_classes

    # -- pieces -------------------------------------------------------------
    def dist(self, x):
        s = torch.exp(self.log_scale)
        return (((x[:, None, :] - self.keys[None]) * s) ** 2).sum(-1)  # (N,K)

    @property
    def tau_blur(self):
        return 1.0 + torch.nn.functional.softplus(self.blur_raw)

    def _weights(self, d, tau, hard):
        if hard:
            return torch.nn.functional.one_hot(d.argmin(1), d.shape[1]).double()
        logits = -d / tau
        if torch.is_tensor(tau) and tau.dim() == 1 and self.kernel_norm:
            # per-key temperatures: Gaussian normalizer, so that a wide key
            # does not dominate everywhere (responsibilities of a GMM)
            logits = logits - 0.5 * self.keys.shape[1] * torch.log(tau)
        return torch.softmax(logits, dim=1)

    def _predict(self, d_q, d_tr, y1h, tau_q, tau_c, loo, hard_q=False, hard_c=False):
        """tau_q: temperature for reading (query → keys); tau_c: for counting
        (training points → keys). Equal for an ordinary model; for the
        shared-values blur only tau_q differs.

        Leave-one-out is computed in closed form without an (N,K,C) tensor:
          P_nk(c) = (n_kc − r·w_nk·[c=y_n] + a·π_c) / (N_k − r·w_nk + a)
          p_n(c)  = Σ_k A_nk (n_kc + a·π_c) − [c=y_n]·Σ_k A_nk·r·w_nk,
          A_nk    = wq_nk / (N_k − r·w_nk + a)
        r = count_scale: when fitting on a random subset of the data, counts are
        scaled up to the full data size (and so is the removed self-count)."""
        w_q = self._weights(d_q, tau_q, hard_q)
        w_c = self._weights(d_tr, tau_c, hard_c)
        r = self.count_scale
        counts = r * (w_c.T @ y1h)                                     # (K,C)
        Nk = counts.sum(1)
        a = torch.exp(self.log_a)
        num = counts + a * self.prior
        if loo:  # remove each training point's own contribution to the counts
            wself = r * w_c                                            # (N,K)
            den = Nk[None] - wself + a
            A = w_q / den
            # The backoff prior must exclude the point's own label too (the
            # counts already do); prior here uses the Laplace smoothing of fit_kv.
            loo_p = (y1h.sum(0, keepdim=True) - y1h + 1.0) / max(len(y1h) - 1 + y1h.shape[1], 1)
            p = A @ counts + a * A.sum(1, keepdim=True) * loo_p \
                - y1h * (A * wself).sum(1, keepdim=True)
            p = p.clamp_min(1e-12)
            ev = (w_q * (Nk[None] - wself)).sum(1)
        else:
            p = w_q @ (num / (Nk + a)[:, None])
            ev = w_q @ Nk
        return p, ev

    def penalty(self, sigma=1.0):
        if not self.local:
            return torch.zeros((), dtype=self.prior.dtype, device=self.prior.device)
        return ((self.d_low**2).sum() + (self.d_high**2).sum()
                + (self.d_mix**2).sum()) / (2 * sigma**2)

    def _forward_local(self, d_q, d_tr, y1h, loo, hard_sharp, parts):
        """Per-key temperatures and mix, looked up at the same keys:
            w_low,i  ∝ exp(−d_i / τ_low,i)     w_high,i ∝ exp(−d_i / τ_high,i)
            mix(x)   = Σ_i w_low,i · mix_i  (+ α₁·log(1+evidence))
            log p    ∝ (1+mix)·log p_low − mix·log p_high
        Values are shared: counted once with the low-temperature weights."""
        t_low = torch.exp(self.d_low)
        t_high = t_low * (1.0 + torch.nn.functional.softplus(self.blur_raw + self.d_high))
        p_s, ev = self._predict(d_q, d_tr, y1h, t_low, t_low, loo,
                                hard_q=hard_sharp, hard_c=hard_sharp)
        p_b, _ = self._predict(d_q, d_tr, y1h, t_high, t_low, loo, hard_c=hard_sharp)
        w_low = self._weights(d_q, t_low, hard_sharp)
        mix = w_low @ (self.alpha[0] + self.d_mix) + self.alpha[1] * torch.log1p(ev)
        logit = (1 + mix)[:, None] * torch.log(p_s) - mix[:, None] * torch.log(p_b)
        p = torch.softmax(logit, dim=1)
        return (p, p_s, p_b) if parts else p

    def forward(self, xq, xtr, y1h, loo=False, hard_sharp=False, parts=False):
        d_tr = self.dist(xtr)
        d_q = d_tr if loo else self.dist(xq)
        if self.local:
            return self._forward_local(d_q, d_tr, y1h, loo, hard_sharp, parts)
        p_s, ev = self._predict(d_q, d_tr, y1h, 1.0, 1.0, loo,
                                hard_q=hard_sharp, hard_c=hard_sharp)
        if not self.contrast:
            return (p_s, p_s, p_s) if parts else p_s
        if self.blur_values == "shared":
            # same model, same counted values; only the reading is blurred
            p_b, _ = self._predict(d_q, d_tr, y1h, self.tau_blur, 1.0, loo,
                                   hard_c=hard_sharp)
        else:
            # blurred copy with its own (blurred) counts
            p_b, _ = self._predict(d_q, d_tr, y1h, self.tau_blur, self.tau_blur, loo)
        alpha = self.alpha[0] + self.alpha[1] * torch.log1p(ev) * self.use_evidence
        if self.mix_space == "prob":   # linear extrapolation of probabilities
            p = ((1 + alpha)[:, None] * p_s - alpha[:, None] * p_b).clamp_min(1e-6)
            p = p / p.sum(1, keepdim=True)
        else:                          # geometric: linear in log-probabilities
            logit = (1 + alpha)[:, None] * torch.log(p_s) - alpha[:, None] * torch.log(p_b)
            p = torch.softmax(logit, dim=1)
        return (p, p_s, p_b) if parts else p


def fit_kv(xtr, ytr, n_classes, n_keys, contrast, seed=0, steps=200, lr=0.05,
           rounds=3, learn_keys=False, blur_values="own", local=False,
           max_fit=20000, reset_local=True, final_steps=None, temp_lr_scale=1.0,
           mix_space="log", use_evidence=True):
    """Fit structure by gradient on leave-one-out bits.

    Keys are placed by k-means in the *learned* metric space and re-placed
    after each round; only the metric, temperatures, Dirichlet strength and
    α are trained by gradient (about D+4 parameters). LOO is an honest
    estimate for such a small structure. With learn_keys=True the keys are
    trained too (K·D more parameters): LOO then over-fits, because keys learn
    to carve cells holding only same-class points.

    For n > max_fit, each gradient step uses a fresh random subset of max_fit
    points, coded leave-one-out against that subset's counts scaled up to n.

    With local=True, per-key parameters belong to a key position, so they are
    reset whenever keys are re-placed (reset_local=True, the default); pass
    reset_local=False only to reproduce the pre-2026-12 recorded runs.
    """
    if rounds < 1 or steps < 0:
        raise ValueError(f"fit_kv: need rounds >= 1 and steps >= 0, got rounds={rounds} steps={steps}")
    if n_keys < 1:
        raise ValueError(f"fit_kv: need n_keys >= 1, got {n_keys}")
    torch.manual_seed(seed)
    prior = (np.bincount(ytr, minlength=n_classes) + 1.0) / (len(ytr) + n_classes)
    model = KVContext(_kmeans_keys(xtr, n_keys, seed), n_classes, prior, contrast,
                      blur_values, local)
    model.keys.requires_grad_(learn_keys)
    model.mix_space, model.use_evidence = mix_space, float(use_evidence)
    X = torch.tensor(xtr)
    Y = torch.nn.functional.one_hot(torch.tensor(ytr), n_classes).double()
    for r in range(rounds):
        if r > 0:  # re-place keys by k-means in the learned metric
            s = np.exp(model.log_scale.detach().numpy())
            with torch.no_grad():
                model.keys.copy_(torch.tensor(_kmeans_keys(xtr * s, n_keys, seed) / s))
                if reset_local:  # per-key parameters belong to the old key positions
                    model.d_low.zero_(); model.d_high.zero_(); model.d_mix.zero_()
        temp = [model.blur_raw, model.d_low, model.d_high]   # temperature parameters
        rest = [p for p in model.parameters()
                if p.requires_grad and all(p is not t for t in temp)]
        opt = torch.optim.Adam([{"params": rest, "lr": lr},
                                {"params": temp, "lr": lr * temp_lr_scale}])
        gen = torch.Generator().manual_seed(seed + r)
        n_steps = final_steps if (final_steps and r == rounds - 1) else steps
        for _ in range(n_steps):
            opt.zero_grad()
            if len(ytr) > max_fit:
                idx = torch.randperm(len(ytr), generator=gen)[:max_fit]
                Xs, Ys = X[idx], Y[idx]
                model.count_scale = len(ytr) / max_fit
            else:
                Xs, Ys = X, Y
            p = model(Xs, Xs, Ys, loo=True)
            model.count_scale = 1.0
            loss = -(torch.log((p * Ys).sum(1))).mean()
            (loss + model.penalty(model.sigma) / len(ytr)).backward()
            opt.step()
    # Full leave-one-out bits on all training rows (the last minibatch loss
    # would depend on the subset and the step count).
    with torch.no_grad():
        model.count_scale = 1.0
        p_full = model(X, X, Y, loo=True)
        model.train_bits = float(-(torch.log((p_full * Y).sum(1))).mean().item() / LOG2)
    model.X, model.Y = X, Y
    return model


@torch.no_grad()
def kv_bits(model, xte, yte, hard_sharp=False):
    p, p_s, p_b = model(torch.tensor(xte), model.X, model.Y,
                        hard_sharp=hard_sharp, parts=True)
    idx = torch.arange(len(yte)), torch.tensor(yte)
    bits = -torch.log2(p[idx]).numpy()
    info = (torch.log2(p_s[idx]) - torch.log2(p_b[idx])).numpy()
    return bits, info


# -- baselines ------------------------------------------------------------

def prior_bits(ytr, yte, n_classes):
    prior = (np.bincount(ytr, minlength=n_classes) + 1.0) / (len(ytr) + n_classes)
    return -np.log2(prior[yte])


def hard_kmeans_bits(xtr, ytr, xte, yte, n_classes, n_keys, seed=0):
    """Classical hard context model: k-means cells + Dirichlet counts, no metric learning."""
    if len(xtr) == 0:
        raise ValueError("hard_kmeans_bits: no training rows")
    km = KMeans(n_clusters=int(min(n_keys, len(xtr))), n_init=3, random_state=seed).fit(xtr)
    prior = (np.bincount(ytr, minlength=n_classes) + 1.0) / (len(ytr) + n_classes)
    counts = np.zeros((km.n_clusters, n_classes))
    np.add.at(counts, (km.labels_, ytr), 1)
    P = (counts + prior) / (counts.sum(1, keepdims=True) + 1.0)
    return -np.log2(P[km.predict(xte), yte])


def _proba_bits(clf, xtr, ytr, xte, yte, n_classes):
    """Bits/label of a sklearn classifier's probabilities, aligned to all classes."""
    clf.fit(xtr, ytr)
    P = np.zeros((len(xte), n_classes))
    P[:, clf.classes_] = clf.predict_proba(xte)
    P = np.clip(P, 1e-12, None)
    P /= P.sum(1, keepdims=True)
    return -np.log2(P[np.arange(len(yte)), yte])


def knn_bits(xtr, ytr, xte, yte, n_classes, k=5):
    """k-nearest-neighbour baseline (uniform votes, Euclidean on the given features).

    Vote fractions are smoothed towards the class prior with one pseudo-count,
    as in the other baselines, so a class absent from the neighbourhood does
    not cost the full −log2(1e-12) clip.
    """
    from sklearn.neighbors import KNeighborsClassifier
    if len(xtr) == 0:
        raise ValueError("knn_bits: no training rows")
    kk = int(min(k, len(xtr)))
    clf = KNeighborsClassifier(n_neighbors=kk).fit(xtr, ytr)
    P = np.zeros((len(xte), n_classes))
    P[:, clf.classes_] = clf.predict_proba(xte)
    prior = (np.bincount(ytr, minlength=n_classes) + 1.0) / (len(ytr) + n_classes)
    P = (P * kk + prior) / (kk + 1.0)
    return -np.log2(P[np.arange(len(yte)), yte])


def gbm_bits(xtr, ytr, xte, yte, n_classes, seed=0):
    """Gradient-boosting baseline (sklearn HistGradientBoosting, default depth)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    if len(xtr) == 0:
        raise ValueError("gbm_bits: no training rows")
    clf = HistGradientBoostingClassifier(random_state=seed)
    return _proba_bits(clf, xtr, ytr, xte, yte, n_classes)


def mlp_bits(xtr, ytr, xte, yte, n_classes, seed=0, hidden=64, epochs=400):
    """Small neural baseline with early stopping on a 20% validation split."""
    if epochs < 1 or hidden < 1:
        raise ValueError(f"mlp_bits: need epochs >= 1 and hidden >= 1, got epochs={epochs} hidden={hidden}")
    if len(ytr) < 5:
        raise ValueError(f"mlp_bits: need at least 5 training rows, got {len(ytr)}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ytr))
    nv = min(max(len(ytr) // 5, 1), len(ytr) - 1)
    va, tr = perm[:nv], perm[nv:]
    net = torch.nn.Sequential(
        torch.nn.Linear(xtr.shape[1], hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, n_classes))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    Xt, Yt = torch.tensor(xtr[tr]), torch.tensor(ytr[tr])
    Xv, Yv = torch.tensor(xtr[va]), torch.tensor(ytr[va])
    lossf = torch.nn.functional.cross_entropy
    best, best_state, patience = np.inf, None, 0
    for _ in range(epochs):
        for b in torch.randperm(len(Yt)).split(128):
            opt.zero_grad()
            lossf(net(Xt[b]), Yt[b]).backward()
            opt.step()
        with torch.no_grad():
            v = lossf(net(Xv), Yv).item()
        if v < best - 1e-5:
            best, patience = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            patience += 1
            if patience > 30:
                break
    if best_state is None:                     # no epoch improved on inf (NaN validation loss)
        raise RuntimeError("mlp_bits: training produced no finite validation loss")
    net.load_state_dict(best_state)
    with torch.no_grad():
        logp = torch.log_softmax(net(torch.tensor(xte)), 1)
    return -logp[torch.arange(len(yte)), torch.tensor(yte)].numpy() / LOG2
