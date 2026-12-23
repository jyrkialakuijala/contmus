"""Regression checks for matched multi-encoder portfolios."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import portfolios


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "results"
        self.enterContext(patch.object(portfolios, "HERE", self.root.parent))
        self.enterContext(patch.object(portfolios, "DUMPS", self.root / "families"))
        self.write("families", portfolios.PORTFOLIOS["619"])
        self.write("families_enc2", ["j_e5"])

    def write(self, group, names, labels=(0, 1)):
        path = self.root / group / "new"
        path.mkdir(parents=True, exist_ok=True)
        data = dict(y_test=labels, N=10, K=2, names=list(names))
        for name in names:
            prob = 0.85 if name == "j_mpnet" else 0.5
            data["P_" + name] = [[prob, 1 - prob], [1 - prob, prob]]
            data["ll_" + name] = [0.]
        np.savez(path / "A_s0.npz", **data)

    def test_supplement_preserves_baseline(self):
        baseline = portfolios.PORTFOLIOS["619+e5"]
        before = portfolios.score(portfolios.load("new", 0)["A"], baseline)
        self.write("families_mpnet", ["j_mpnet"])
        data = portfolios.load("new", 0)["A"]
        self.assertEqual(before, portfolios.score(data, baseline))
        loss, _, weights = portfolios.score(data, portfolios.PORTFOLIOS["619+e5+mpnet"])
        self.assertAlmostEqual(loss, -np.log2(0.55))
        self.assertAlmostEqual(weights["j_mpnet"], 1 / 7)

    def test_mismatch_rejected(self):
        self.write("families_mpnet", ["j_mpnet"], (1, 0))
        with self.assertRaisesRegex(ValueError, "y_test"):
            portfolios.load("new", 0)

    def test_duplicate_rejected(self):
        self.write("families_enc2", ["j_e5", "j_mpnet"])
        self.write("families_mpnet", ["j_mpnet"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            portfolios.load("new", 0)
