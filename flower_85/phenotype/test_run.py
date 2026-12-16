import unittest

import numpy as np
import pandas as pd
from scipy.special import softmax

from .run import logits, predict, similarities, transform
from .score import apply


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 30 * 4
        self.tr = pd.DataFrame(
            {
                "Id": np.arange(n),
                "Target": np.repeat(np.arange(30), 4),
                "bouquet_id": np.arange(n) // 2,
                "object_type": np.tile(["bud", "flower", "bud", "flower"], 30),
                "dataset_tag": np.tile(["A", "A", "B", "B"], 30),
            }
        )
        self.colors = rng.random((n, 6))
        self.blocks = [(rng.normal(size=(size, 3, 8))) for size in (n, n, 5)]

    def test_equal_similarity_does_not_favour_many_prototypes(self):
        scores = logits(
            (np.ones((2, 3)), np.log([1.0, 0.8, 0.2]), np.array([0, 1, 1])), 7.0
        )
        np.testing.assert_allclose(scores, 7.0)

    def test_prototype_weights_sum_to_one_within_species(self):
        x = transform([self.blocks], np.arange(len(self.tr)), None)
        for _, (sim, prior, labels) in similarities(self.tr, *x, self.colors):
            np.testing.assert_allclose(np.bincount(labels, weights=np.exp(prior)), 1.0)
            self.assertTrue(np.isfinite(sim).all())

    def test_each_prediction_independent_of_other_queries(self):
        table = pd.DataFrame(
            {
                "mode": ["single", "latent"],
                "selected": [True, True],
                "expanded_share": [1.0, 1.0],
                "scale": [17.0, 18.0],
            }
        )
        a = predict(self.tr, [self.blocks], self.colors, table)
        self.blocks[-1][1:] *= -1
        b = predict(self.tr, [self.blocks], self.colors, table)
        for key in ["single", "multi"]:
            np.testing.assert_allclose(a[key][0], b[key][0])
            np.testing.assert_allclose(np.exp(a[key]).sum(1), 1.0)

    def test_no_prototype_difference_leaves_anchor_unchanged(self):
        p = softmax(np.arange(4).reshape(2, 2), axis=1)
        z = np.log(p[:, ::-1])
        np.testing.assert_allclose(apply(p, z, z)["multi_delta025"], p)


if __name__ == "__main__":
    unittest.main()
