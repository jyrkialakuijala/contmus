"""Run from proto with ../.venv/bin/python -m unittest test_benchmark_regressions."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import m2_family as m2
import or_test
import sentence_order_bench as bench


class BenchmarkTests(unittest.TestCase):
    def test_resume_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(m2, "DIR", Path(tmp)):
            path = Path(tmp) / "result.npz"
            meta = dict(K=2, N=3, y_test=[0])
            m2.save_result(path, dict(meta, names=["j_dq"], P_j_dq=[[1, 0]], ll_j_dq=[0]))
            self.assertEqual(m2.pending(path, m2.NAMES, "bge", "A"), ["j_m2"])
            m2.save_result(path, dict(meta, names=["j_m2"], P_j_m2=[[0, 1]], ll_j_m2=[0]))
            self.assertEqual(m2.pending(path, m2.NAMES, "bge", "A"), ["j_m2"])
            with patch.object(m2, "task_sentences", return_value=[["one"]]):
                self.assertEqual(m2.sentence_source("bge", "A"), "document")
                m2.save_result(path, dict(meta, names=["j_m2"], m2_source="document"))
                self.assertFalse(m2.pending(path, m2.NAMES, "bge", "A"))
            with patch.object(m2, "task_sentences", return_value=[["one", "two"]]):
                with self.assertRaises(FileNotFoundError):
                    m2.sentence_source("bge", "A")
            (Path(tmp) / "bge_sents").mkdir()
            (Path(tmp) / "bge_sents/A.npz").touch()
            self.assertEqual(m2.pending(path, m2.NAMES, "bge", "A"), ["j_m2"])
            with np.load(path) as z:
                np.testing.assert_array_equal(z["P_j_dq"], [[1, 0]])
                np.testing.assert_array_equal(z["P_j_m2"], [[0, 1]])

    def test_noncontiguous_alignment(self):
        means = np.eye(6)
        m2.check_alignment(means, [4, 0], [2], means[[4, 0]], means[[2]], "A")
        with self.assertRaises(ValueError):
            m2.check_alignment(means, [4, 0], [2], means[[0, 4]], means[[2]], "A")

    def test_partial_or_both_orders(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            for task in ("NL_A", "NL_B"):
                for group in ("families", "families_or"):
                    path = Path("results") / group / "new"
                    path.mkdir(parents=True, exist_ok=True)
                    np.savez(path / f"{task}_s0.npz", K=1)
            path = Path("results/families_enc2/new")
            path.mkdir(parents=True)
            np.savez(path / "NL_B_s0.npz", names=["j_e5"])
            for reverse in (False, True):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), patch.object(
                    or_test, "sorted", lambda seq: sorted(seq, reverse=reverse), create=True
                ):
                    or_test.report("new:0")
                self.assertIn("1/2 tasks {'619+e5'", buf.getvalue())
                self.assertIn("2/2 tasks {'619'", buf.getvalue())

    def test_fold_isolation(self):
        rng = np.random.default_rng(2)
        counts = np.full(8, 3)
        E = rng.normal(size=(24, 5)).astype("f")
        x = torch.tensor(rng.normal(size=(8, 5)), dtype=torch.float32)
        y = torch.arange(8) % 2
        def collect():
            features = []
            def fit(a, labels, K, mask):
                features.append(a.clone())
                return torch.zeros(1, 1, a.shape[1] + 1, K), 0
            def learned(tr, *args):
                features.extend([tr.x, tr.E])
                return torch.zeros(1), 0
            with patch.object(bench, "fit", fit), patch.object(bench, "train_learned_pairs", learned):
                bench.score_split(x, y, 2, E, counts, [0, 2, 4, 5, 6, 7], [1, 3])
            return features
        before = collect()
        x[[1, 3]] *= 100
        E[3:6] *= 100
        for a, b in zip(before, collect(), strict=True):
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
