"""Tests of champion.py and of the leave-one-out prior it compares.

Run from proto with ../.venv/bin/python -m unittest test_champion
"""
import unittest

import torch

import champion
import ideas_wave2c as w
import precond_fit
import sslr


class PriorTests(unittest.TestCase):
    def setUp(self):
        dt = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, dt)
        self.addCleanup(setattr, sslr, "loo_prior", sslr.loo_prior)
        torch.set_default_dtype(torch.float64)

    def fit_noise(self, prior, n=200, K=20):
        """(training, test) bits when the labels do not depend on x: log2 K is the floor."""
        g = torch.Generator().manual_seed(0)
        x = torch.nn.functional.normalize(torch.randn(n + 1000, 32, generator=g), dim=1)
        y = torch.randint(0, K, (n + 1000,), generator=g)
        Y = torch.nn.functional.one_hot(y[:n], K).double()
        sslr.loo_prior = prior
        F = sslr.readings(x[:n], x[:n], Y, w.LADDER, w.A, False, self_loo=True)
        Fe = sslr.readings(x[n:], x[:n], Y, w.LADDER, w.A, False)
        m = precond_fit.fit(x[:n], y[:n], F, [(0.03, 1.0, 4.0)], K, w.B16)
        with torch.no_grad():
            return (float(sslr.bits(m(x[:n], F), y[:n], False).mean()),
                    float(sslr.bits(m(x[n:], Fe), y[n:], False).mean()))

    def test_loo_prior_does_not_reveal_labels(self):
        """Every reading of a training row lacks its own label equally, so with Σc = 1 no contrast
        of temperatures can recover it. One constant prior lets cold − hot recover it."""
        floor = float(torch.log2(torch.tensor(20.0)))
        train, test = self.fit_noise(sslr.loo_prior)
        train_const, test_const = self.fit_noise(champion.constant_prior)
        self.assertGreater(train, floor - 0.1)
        self.assertLess(train_const, floor - 0.5)
        self.assertLess(test, test_const - 0.1)

    def test_constant_prior_is_the_old_formula(self):
        Y = torch.nn.functional.one_hot(torch.tensor([0, 1, 1, 2]), 3).double()
        want = (Y.sum(0) + 0.5) / (4 + 1.5)
        self.assertTrue(torch.equal(champion.constant_prior(Y), want.expand(4, 3)))


if __name__ == "__main__":
    unittest.main()
