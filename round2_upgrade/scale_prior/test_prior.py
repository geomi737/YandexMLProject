import unittest

import numpy as np
from scipy.stats import multivariate_t

from .run import evidence, log_density, moments


class TestScalePrior(unittest.TestCase):
    def test_pooled_moments(self):
        x = np.arange(20).reshape(10, 2)
        prior = moments(x[:4], (np.zeros(2), np.eye(2)), 0)
        mean, second = moments(x[4:], prior, 4)
        np.testing.assert_allclose(mean, x.mean(axis=0))
        np.testing.assert_allclose(second, x.T @ x / len(x))

    def test_density_up_to_constant(self):
        x = np.array([[0, 0], [1, 0], [-1, 1], [1, 2], [4, -4]])
        params = moments(x, (np.zeros(2), np.eye(2)), 0)
        scale = (np.cov(x.T, bias=True) + 1e-4 * np.eye(2)) * (4 / 6)
        expected = multivariate_t.logpdf(x, loc=params[0], shape=scale, df=6)
        found = log_density(x, params)
        np.testing.assert_allclose(found - found[0], expected - expected[0])

    def test_queries_independent_with_sparse_classes(self):
        rng = np.random.default_rng(16)
        train = rng.normal(size=(100, 8))
        query = rng.normal(size=(11, 8))
        y = np.arange(100) % 4
        source = np.arange(100) % 2
        together = evidence(train, y, source, query)
        first = evidence(train, y, source, query[:1])
        self.assertEqual(together.shape, (11, 30))
        self.assertTrue(np.isfinite(together).all())
        np.testing.assert_allclose(together[:1], first, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
