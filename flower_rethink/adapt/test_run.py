import unittest

import numpy as np
from sklearn.preprocessing import normalize

from .run import solve, splits, tangent


class TestAdapter(unittest.TestCase):
    def test_kernel_is_symmetric_positive(self):
        x = normalize(np.random.default_rng(42).normal(size=(42, 4)))
        k = tangent(x @ x.T)
        np.testing.assert_allclose(k, k.T)
        np.testing.assert_allclose(np.diag(k), 1.0, atol=1e-7)
        self.assertGreater(np.linalg.eigvalsh(k).min(), -1e-6)

    def test_partition_may_not_split_bouquets(self):
        groups = np.repeat(np.arange(5), 2)
        self.assertEqual(len(list(splits(groups, groups))), 5)
        with self.assertRaises(ValueError):
            list(splits(groups, np.arange(10) % 5))

    def test_query_independence(self):
        rng = np.random.default_rng(93)
        x = normalize(rng.normal(size=(64, 32)))
        gram = tangent(x @ x.T)
        common = rng.normal(size=(len(x), 30, 2)) / 9
        anchor = rng.normal(size=(len(x), 30))
        y = np.arange(len(x)) % 30
        fit, query = np.arange(60), np.arange(60, 64)
        for power in (0.0, 0.5, 1.0):
            p = solve(gram, common, y, fit, query, anchor, 0.35, 2, power)
            # Discard all query labels and all but one request from the prediction batch.
            q = solve(gram, common, y[fit], fit, query[:1], anchor, 0.35, 2, power)
            np.testing.assert_allclose(p[:1], q, atol=1e-9)
            np.testing.assert_allclose(p.sum(1), 1.0)


if __name__ == "__main__":
    unittest.main()
