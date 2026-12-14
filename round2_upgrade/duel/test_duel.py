"""Small independent checks for paired decision signs and held-out labels."""

import unittest

import numpy as np
import pandas as pd
from scipy.special import softmax

from .calibrate import features, predict
from .multiclass import evidence
from .residual import variants
from .run import align, choices, margins


class TestPairwise(unittest.TestCase):
    def test_svm_direction(self):
        tr = pd.DataFrame(
            {"Id": np.arange(4), "Target": [1, 1, 7, 7], "bouquet_id": [10, 11, 12, 13]}
        )
        x = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0])
        gram = np.outer(x, x[:4])
        first = np.array([1, 7, 1, 7])
        score = margins(tr, gram, first, 8 - first)
        np.testing.assert_array_equal(score > 0, [False, True, True, False])
        np.testing.assert_allclose(score, -margins(tr, gram, 8 - first, first))

    def test_all_pairs_prefer_matching_visual_support(self):
        labels = np.tile(np.arange(30), 3)
        tr = pd.DataFrame(
            {"Id": np.arange(90), "Target": labels, "bouquet_id": np.arange(90)}
        )
        x = np.eye(30)[labels]
        gram = np.vstack([x, np.eye(30)[[2, 14]]]) @ x.T
        for score in evidence(gram, tr, np.full((2, 30), 1 / 30)):
            np.testing.assert_array_equal(score.argmax(1), [2, 14])

    def test_top_two_only(self):
        base = np.array([[0.6, 0.25, 0.15], [0.45, 0.46, 0.09]])
        peer = np.array([[0.01, 0.04, 0.95], [0.10, 0.10, 0.80]])
        preds, _ = choices(base, peer, np.array([2.0, -1.0]))
        for y in preds.values():
            self.assertTrue(np.isin(y, [0, 1]).all())
        np.testing.assert_array_equal(preds["pair_svm"], [1, 1])

    def test_missing_ids(self):
        with self.assertRaises(ValueError):
            align({"ids": np.array(["a", "b"])}, ["a", "c"])

    def test_identity_filter(self):
        base = np.array([[0.1, 0.9], [0.6, 0.4]])
        peer = np.array([[0.2, 0.8], [0.9, 0.1]])
        scores = variants(base, [peer], [peer])
        for k in ("soft_delta", "soft_ratio", "soft_disagreement"):
            np.testing.assert_allclose(scores[k], base)

    def test_queries_cannot_use_own_labels(self):
        rng = np.random.default_rng(99)
        p = softmax(rng.normal(size=(90, 30)), axis=1)
        prior = np.zeros(30)
        x = features([p] * 4, prior)
        y = np.tile(np.arange(30), 3)
        fit = np.arange(60)
        q = np.arange(60, 90)
        scores = predict(x, np.log(p), fit, q, y, prior)
        y[q] = (y[q] + 1) % 30
        np.testing.assert_allclose(scores, predict(x, np.log(p), fit, q, y, prior))
        np.testing.assert_allclose(scores.sum(2), 1.0)


if __name__ == "__main__":
    unittest.main()
