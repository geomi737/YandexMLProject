import unittest

import numpy as np

from .run import coupling, neighbors, project, shortlist, transport


class TransportTests(unittest.TestCase):
    def test_capacity_limits_repeated_best_match(self):
        scores = np.array([[[1.0, 0.0], [1.0, 0.0]]], dtype=np.float32)
        value, error = transport(scores)
        self.assertAlmostEqual(float(value[0]), 0.5)
        self.assertEqual(float(scores.max(-1).mean()), 1)
        self.assertLess(float(error.max()), 1e-5)

    def test_balanced_after_rounding_and_permutation(self):
        rng = np.random.default_rng(42)
        scores = rng.uniform(-1, 1, (4, 7, 11)).astype(np.float32)
        plan = coupling(scores)
        self.assertTrue((plan >= 0).all())
        np.testing.assert_allclose(plan.sum(-1), 1 / 7, atol=1e-6)
        np.testing.assert_allclose(plan.sum(-2), 1 / 11, atol=1e-6)
        np.testing.assert_allclose(coupling(scores[:, ::-1])[:, ::-1], plan, atol=1e-6)

    def test_one_reference_per_bouquet(self):
        y = np.repeat(np.arange(30), 3)
        groups = np.tile([7, 7, 8], 30)
        scores = np.tile([1.0, 0.99, 0.35], (2, 30))
        idx = shortlist(scores, y, groups)
        np.testing.assert_array_equal(idx[0, :, 0], np.arange(0, 90, 3))
        np.testing.assert_array_equal(idx[0, :, 1], np.arange(2, 90, 3))
        with self.assertRaises(ValueError):
            shortlist(scores, y, np.zeros_like(y))

    def test_projection_independent_of_other_queries(self):
        rng = np.random.default_rng(43)
        bank = rng.normal(size=(11, 49, 56)).astype(np.float16)
        queries = rng.normal(size=(2, 5, 49, 56)).astype(np.float16)
        batch = project(bank, queries)
        alone = project(bank, queries[:, :1])
        np.testing.assert_allclose(batch[:12], alone, atol=1e-6)

    def test_density_excludes_own_and_repeated_bouquets(self):
        x = np.arange(12.0).reshape(6, 2)
        ids = np.array([3, 5, 5, 6, 4, 3])
        selected = ids[neighbors(x, ids, k=3)]
        for own, refs in zip(ids, selected, strict=True):
            self.assertEqual(set(refs), set(ids) - {own})
        with self.assertRaises(ValueError):
            neighbors(x, ids, k=4)


if __name__ == "__main__":
    unittest.main()
