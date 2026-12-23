"""Regression tests for the core modules (sslr, models, data, portfolios, precond_fit).

Run from proto with ../.venv/bin/python -m unittest test_core_regressions
"""
import unittest

import numpy as np
import torch

import data
import models
import portfolios
import precond_fit
import sslr

torch.set_default_dtype(torch.float64)


def _unit(rows):
    return torch.nn.functional.normalize(rows, dim=1)


class ReadingsTests(unittest.TestCase):
    def test_self_loo_rejects_non_square(self):
        xq = _unit(torch.randn(3, 4))
        xs = _unit(torch.randn(5, 4))
        ys = torch.nn.functional.one_hot(torch.tensor([0, 1, 0, 1, 0]), 2).double()
        with self.assertRaisesRegex(ValueError, "self_loo"):
            sslr.readings(xq, xs, ys, [0.1], 0.01, False, self_loo=True)

    def test_unit_norm_matches_cosine_formula(self):
        rng = torch.Generator().manual_seed(0)
        xq = _unit(torch.randn(6, 5, generator=rng))
        xs = _unit(torch.randn(7, 5, generator=rng))
        ys = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 0, 1, 2, 0]), 3).double()
        got = sslr.readings(xq, xs, ys, [0.05, 0.2], 0.01, False)
        # Reference: the old 2 - 2*cos distance, computed independently.
        prior = (ys.sum(0) + 0.5) / (len(ys) + 1.5)
        d = (2 - 2 * xq @ xs.T).clamp_min(0)
        for j, t in enumerate((0.05, 0.2)):
            w = torch.exp(-d / t)
            p = (w @ ys + 0.01 * prior) / (w.sum(1, keepdim=True) + 0.01)
            torch.testing.assert_close(got[:, :, j], torch.log(p.clamp_min(1e-12)))

    def test_non_unit_rows_use_euclidean_distance(self):
        xq = torch.tensor([[2.0, 0.0]])
        xs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        ys = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        p = torch.exp(sslr.readings(xq, xs, ys, [1.0], 0.0, False)[0, :, 0])
        # Squared distances are 1 and 5, so p0 = e^-1 / (e^-1 + e^-5).
        self.assertAlmostEqual(float(p[0]), float(1 / (1 + np.exp(-4))), places=12)

    def test_bad_taus_rejected(self):
        x = _unit(torch.randn(4, 3))
        y = torch.nn.functional.one_hot(torch.arange(4) % 2, 2).double()
        for taus in ([0.0], [-1.0], [float("nan")], []):
            with self.assertRaises(ValueError):
                sslr.readings(x, x, y, taus, 0.01, False)


class LooPriorTests(unittest.TestCase):
    def test_loo_prior_excludes_own_row(self):
        ys = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        pr = sslr.loo_prior(ys)
        # Row 0 sees counts (1, 1) smoothed by 0.5 over n-1=2 rows: (1.5, 1.5)/3.
        torch.testing.assert_close(pr[0], torch.tensor([0.5, 0.5]))
        self.assertAlmostEqual(float(pr.sum(1).min()), 1.0, places=12)

    def test_readings_own_label_does_not_move_own_reading(self):
        torch.manual_seed(0)
        x = _unit(torch.randn(40, 8))
        y = torch.randint(0, 3, (40,))
        Y = torch.nn.functional.one_hot(y, 3).double()
        y2 = y.clone(); y2[0] = (y[0] + 1) % 3
        Y2 = torch.nn.functional.one_hot(y2, 3).double()
        F1 = sslr.readings(x, x, Y, sslr.LADDER, 0.003, False, self_loo=True)
        F2 = sslr.readings(x, x, Y2, sslr.LADDER, 0.003, False, self_loo=True)
        torch.testing.assert_close(F1[0], F2[0], atol=0, rtol=0)
        self.assertGreater(float((F1[1] - F2[1]).abs().max()), 1e-6)

    def test_kvcontext_own_label_does_not_move_own_prediction(self):
        rng = np.random.default_rng(0)
        prob = data.make_problem(seed=0)
        x, y = prob.sample(rng, 50)
        m = models.fit_kv(x, y, prob.n_classes, 8, contrast=False, steps=2, rounds=1)
        X = m.X
        y_flip = torch.tensor(y.copy()); y_flip[0] = (y_flip[0] + 1) % prob.n_classes
        Y2 = torch.nn.functional.one_hot(y_flip, prob.n_classes).double()
        with torch.no_grad():
            p1 = m(X, X, m.Y, loo=True)
            p2 = m(X, X, Y2, loo=True)
        torch.testing.assert_close(p1[0], p2[0], atol=1e-9, rtol=1e-9)
        self.assertGreater(float((p1[1] - p2[1]).abs().max()), 0.0)


class ReadingsWTests(unittest.TestCase):
    def test_readings_w_own_label_does_not_move_own_reading(self):
        from ideas import dist
        from ideas_s4 import readings_w
        torch.manual_seed(0)
        x = _unit(torch.randn(40, 8))
        y = torch.randint(0, 3, (40,))
        Y = torch.nn.functional.one_hot(y, 3).double()
        y2 = y.clone(); y2[0] = (y[0] + 1) % 3
        Y2 = torch.nn.functional.one_hot(y2, 3).double()
        ew = torch.ones(40)
        F1 = readings_w(dist(x, x), Y, ew, sslr.LADDER, 0.003, loo=True)
        F2 = readings_w(dist(x, x), Y2, ew, sslr.LADDER, 0.003, loo=True)
        torch.testing.assert_close(F1[0], F2[0], atol=0, rtol=0)
        self.assertGreater(float((F1[1] - F2[1]).abs().max()), 1e-6)

    def test_readings_w_rejects_non_square_loo(self):
        from ideas_s4 import readings_w
        with self.assertRaisesRegex(ValueError, "square"):
            readings_w(torch.zeros(3, 5), torch.ones(5, 2), torch.ones(5), [0.1], 0.01, loo=True)


class BaselineTests(unittest.TestCase):
    def test_knn_and_gbm_bits(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(60, 4)); y = (x[:, 0] > 0).astype(int)
        for fn in (models.knn_bits, models.gbm_bits):
            bits = fn(x, y, x, y, 3)  # class 2 never seen: alignment must not crash
            self.assertEqual(bits.shape, (60,))
            self.assertTrue(np.isfinite(bits).all())


class SSLRConstTests(unittest.TestCase):
    def test_unseen_multilabel_class_is_held_constant(self):
        m = sslr.SSLR(1, 3, 2, 0)
        m.const = torch.tensor([True, False])
        m.const_logit = torch.tensor([2.0, 0.0])
        z = m(torch.zeros(4, 3), None)
        torch.testing.assert_close(z[0, :, 0], torch.full((4,), 2.0))
        torch.testing.assert_close(z[0, :, 1], torch.zeros(4))

    def test_no_const_by_default(self):
        m = sslr.SSLR(2, 3, 2, 0)
        z = m(torch.zeros(4, 3), None)
        torch.testing.assert_close(z, torch.zeros(2, 4, 2))


class ModelsTests(unittest.TestCase):
    def test_kmeans_clipped_to_sample_count(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(20, 3)), rng.integers(2, size=20)
        bits = models.hard_kmeans_bits(x, y, x, y, 2, n_keys=64)
        self.assertEqual(bits.shape, (20,))
        self.assertTrue(np.isfinite(bits).all())

    def test_fit_kv_with_zero_steps(self):
        prob = data.make_problem(seed=0)
        x, y = prob.sample(np.random.default_rng(0), 60)
        m = models.fit_kv(x, y, prob.n_classes, 8, contrast=False, steps=0, rounds=1)
        self.assertTrue(np.isfinite(m.train_bits))
        bits, _ = models.kv_bits(m, x, y)
        self.assertTrue(np.isfinite(bits).all())

    def test_mlp_rejects_zero_epochs(self):
        with self.assertRaisesRegex(ValueError, "epochs"):
            models.mlp_bits(np.zeros((10, 2)), np.zeros(10, dtype=int),
                            np.zeros((2, 2)), np.zeros(2, dtype=int), 2, epochs=0)


class DataTests(unittest.TestCase):
    def test_logpdf_cached_and_finite(self):
        prob = data.make_problem(seed=1)
        x, _ = prob.sample(np.random.default_rng(0), 30)
        for _, cmp in prob.mixtures[0]:
            a = cmp.logpdf(x[:, : prob.d_info])
            b = cmp.logpdf(x[:, : prob.d_info])
            np.testing.assert_allclose(a, b)
            self.assertTrue(np.isfinite(a).all())

    def test_bayes_bits_finite(self):
        prob = data.make_problem(seed=2)
        x, y = prob.sample(np.random.default_rng(0), 50)
        self.assertTrue(np.isfinite(prob.bayes_bits(x, y)).all())

    def test_bad_label_noise_rejected(self):
        prob = data.make_problem(seed=0)
        prob.label_noise = 2.0
        with self.assertRaisesRegex(ValueError, "label_noise"):
            prob.sample(np.random.default_rng(0), 5)


class PortfolioTests(unittest.TestCase):
    def test_missing_family_is_named(self):
        d = {"K": 2, "y_test": np.array([0]), "ll_LR": np.array([0.0]),
             "P_LR": np.array([[0.5, 0.5]])}
        with self.assertRaisesRegex(ValueError, "dense"):
            portfolios.score(d, {"LR": 0.5, "dense": 0.5})

    def test_nonpositive_prior_rejected(self):
        d = {"K": 2, "y_test": np.array([0]), "ll_LR": np.array([0.0]),
             "P_LR": np.array([[0.5, 0.5]])}
        with self.assertRaisesRegex(ValueError, "positive"):
            portfolios.score(d, {"LR": 0.0})


class PrecondTests(unittest.TestCase):
    def test_zero_matrix_rejected(self):
        with self.assertRaisesRegex(ValueError, "all zeros"):
            precond_fit.Axes(torch.zeros(4, 3))

    def test_axes_reconstruct_gram(self):
        x = torch.randn(20, 5)
        ax = precond_fit.Axes(x)
        z = ax(x)
        torch.testing.assert_close(z @ z.T, x @ x.T, atol=1e-8, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
