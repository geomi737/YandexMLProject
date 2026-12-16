import unittest

import numpy as np
import pandas as pd

from . import run, tangent


class InvarianceTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(16)
        self.y = np.tile(np.arange(30), 4)
        self.z = self.rng.normal(size=(len(self.y), 2, 30))
        self.x = self.rng.normal(size=(len(self.y), 12))

    def test_quality_model_excludes_target_columns(self):
        a = run.fit_drift(self.z, self.x, self.y, self.x[:5])
        self.z[np.arange(len(self.y)), :, self.y] = 100
        b = run.fit_drift(self.z, self.x, self.y, self.x[:5])
        np.testing.assert_array_equal(a, b)

    def test_hidden_candidates_cannot_affect_pairwise_margin(self):
        first, second = np.array([0, 2]), np.array([2, 0])
        x = self.z[[1, 1]].copy()
        a = run.pair_margins(self.z, self.y, x, first, second)
        np.testing.assert_allclose(a[:, 0], -a[:, 1], atol=1e-8)
        # Both columns are invisible in both fit and query rows.
        self.z[:, :, [0, 2]] += 20
        x[:, :, [0, 2]] -= 30
        b = run.pair_margins(self.z, self.y, x, first, second)
        np.testing.assert_allclose(a, b)

    def test_adjustment_log_odds_are_bounded(self):
        p = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]])
        result = run.adjust(
            p, np.array([0, 1]), np.array([1, 0]), np.array([-2.0, 2.0])
        )
        np.testing.assert_allclose(result.sum(1), 1)
        gain = np.log(result / p)
        np.testing.assert_allclose(gain[:, 0] - gain[:, 1], run.LIMIT)

    def test_projection_removes_parallel_changes(self):
        data = self.rng.normal(size=(32, 2, 2, 12))
        first = tangent.orientation(data)
        np.testing.assert_allclose((first * data[:, 0]).sum(2), 0, atol=1e-12)
        data[:, 1] += 2 * data[:, 0]
        np.testing.assert_allclose(first, tangent.orientation(data), atol=1e-12)

    def test_other_queries_do_not_influence_estimates(self):
        tr = pd.DataFrame({"Target": self.y})
        data = self.rng.normal(size=(len(tr) + 7, 2, 2, 16)).astype(np.float32)
        a = tangent.estimate(tr, data, 1.0)
        data[-6:] *= 30
        b = tangent.estimate(tr, data, 1.0)
        for key in a:
            np.testing.assert_array_equal(a[key][0], b[key][0])

    def test_inner_tuning_rejects_outer_fold(self):
        tr = pd.DataFrame({"Target": self.y, "fold": self.y % 3})
        with self.assertRaises(ValueError):
            run.tune(tr, self.z, self.x)
        with self.assertRaises(ValueError):
            tangent.tune(self.z, tr)


if __name__ == "__main__":
    unittest.main()
