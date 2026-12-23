"""Synthetic multi-class data with heavy overlap and known Bayes posterior.

Each class is a mixture of components drawn from a shared bank (so classes
overlap heavily) plus one private component. Component families: Gaussian
(full covariance), multivariate Student-t (df=3) and rotated Laplace.
Some dimensions are pure noise (identical for all classes). A fraction of
labels is replaced by a uniformly random label.

Because the generator is known, the Bayes-optimal conditional code length
H(Y|X) in bits can be computed exactly per sample: the floor no learner can
beat.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import logsumexp


def _random_rotation(rng, d):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(np.diag(r))


@dataclass
class Component:
    family: str          # "gauss" | "student" | "laplace"
    mean: np.ndarray
    rot: np.ndarray      # rotation
    scales: np.ndarray   # per-axis scale in the rotated frame

    def sample(self, rng, n):
        d = len(self.mean)
        if self.family == "gauss":
            z = rng.normal(size=(n, d))
        elif self.family == "student":
            g = rng.normal(size=(n, d))
            u = rng.chisquare(3, size=(n, 1))
            z = g / np.sqrt(u / 3)
        else:  # laplace
            z = rng.laplace(size=(n, d))
        return self.mean + (z * self.scales) @ self.rot.T

    def logpdf(self, x):
        x = np.atleast_2d(x)
        if self.family in ("gauss", "student"):
            dist = getattr(self, "_dist", None)
            if dist is None:
                cov = (self.rot * self.scales**2) @ self.rot.T
                dist = (stats.multivariate_normal(self.mean, cov) if self.family == "gauss"
                        else stats.multivariate_t(self.mean, cov, df=3))
                object.__setattr__(self, "_dist", dist)
            return dist.logpdf(x)
        z = ((x - self.mean) @ self.rot) / self.scales
        return np.sum(-np.log(2 * self.scales) - np.abs(z), axis=1)


@dataclass
class Problem:
    n_classes: int
    d_info: int
    d_noise: int
    noise_scale: float
    label_noise: float
    priors: np.ndarray
    # per class: list of (weight, Component)
    mixtures: list = field(default_factory=list)

    @property
    def dim(self):
        return self.d_info + self.d_noise

    def sample(self, rng, n):
        if n < 0:
            raise ValueError(f"Problem.sample: need n >= 0, got {n}")
        if not (0.0 <= self.label_noise <= 1.0):
            raise ValueError(f"Problem.sample: label_noise must be in [0, 1], got {self.label_noise}")
        y_true = rng.choice(self.n_classes, size=n, p=self.priors)
        x = np.empty((n, self.d_info))
        for c in range(self.n_classes):
            idx = np.flatnonzero(y_true == c)
            if len(idx) == 0:
                continue
            ws = np.array([w for w, _ in self.mixtures[c]])
            comp = rng.choice(len(ws), size=len(idx), p=ws)
            for j, (_, cmp) in enumerate(self.mixtures[c]):
                sel = idx[comp == j]
                if len(sel):
                    x[sel] = cmp.sample(rng, len(sel))
        noise = rng.normal(scale=self.noise_scale, size=(n, self.d_noise))
        y = y_true.copy()
        flip = rng.random(n) < self.label_noise
        y[flip] = rng.integers(self.n_classes, size=flip.sum())
        return np.hstack([x, noise]), y

    def log2_posterior(self, x):
        """Exact log2 p(y_observed | x) for every class, shape (n, C)."""
        xi = x[:, : self.d_info]  # noise dims cancel out
        lj = np.empty((len(x), self.n_classes))
        for c in range(self.n_classes):
            terms = [np.log(w) + cmp.logpdf(xi) for w, cmp in self.mixtures[c]]
            lj[:, c] = np.log(self.priors[c]) + logsumexp(np.stack(terms), axis=0)
        p_clean = np.exp(lj - logsumexp(lj, axis=1, keepdims=True))
        p = (1 - self.label_noise) * p_clean + self.label_noise / self.n_classes
        return np.log2(p)

    def bayes_bits(self, x, y):
        return -self.log2_posterior(x)[np.arange(len(y)), y]


def make_problem(seed=0, n_classes=5, d_info=4, d_noise=4, bank_size=8,
                 spread=1.5, noise_scale=2.0, label_noise=0.05):
    rng = np.random.default_rng(seed)
    families = ["gauss", "student", "laplace"]

    def new_component():
        return Component(
            family=families[rng.integers(3)],
            mean=rng.normal(scale=spread, size=d_info),
            rot=_random_rotation(rng, d_info),
            scales=rng.uniform(0.4, 1.3, size=d_info),
        )

    bank = [new_component() for _ in range(bank_size)]
    mixtures = []
    for _ in range(n_classes):
        k = rng.integers(2, 5)  # 2..4 shared components
        chosen = [bank[i] for i in rng.choice(bank_size, size=k, replace=False)]
        chosen.append(new_component())  # one private component
        ws = rng.dirichlet(np.full(len(chosen), 2.0))
        mixtures.append(list(zip(ws, chosen)))
    priors = rng.dirichlet(np.full(n_classes, 5.0))
    return Problem(n_classes, d_info, d_noise, noise_scale, label_noise,
                   priors, mixtures)
