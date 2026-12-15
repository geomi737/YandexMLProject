import unittest

import numpy as np
from scipy.special import softmax

from .consensus import decisions, fit_rule
from .run import features, fit_gate, fit_ratio


class TestPatched(unittest.TestCase):
    def test_support_only(self):
        rng = np.random.default_rng(42)
        base = softmax(rng.normal(size=(90, 30)), 1)
        patch = softmax(rng.normal(size=(90, 4, 30)), 2)
        gate, gap, diff = features(base, patch)
        y = np.arange(90) % 30
        fit = np.arange(60)
        query = np.arange(60, 90)
        prior = np.log(np.bincount(y[fit]))
        for labels in [y, y[fit]]:
            shift = fit_gate(gate, gap, labels, base, fit, query, prior, diff)
            delta = fit_ratio(base, patch, labels, fit, query, prior)
            if len(labels) == len(y):
                expected = shift, delta
            else:
                np.testing.assert_allclose(shift, expected[0])
                np.testing.assert_allclose(delta, expected[1])

    def test_no_disagreement_cannot_change_predictions(self):
        rng = np.random.default_rng(42)
        base = softmax(rng.normal(size=(90, 30)), 1)
        patch = np.repeat(base[:, None, :], 4, axis=1)
        gate, gap, diff = features(base, patch)
        y = np.arange(90) % 30
        fit = np.arange(60)
        query = np.arange(60, 90)
        shift = fit_gate(gate, gap, y, base, fit, query, np.zeros(30), diff)
        np.testing.assert_array_equal(shift, np.zeros_like(shift))
        a, b, masks = decisions(base, patch)
        self.assertEqual(fit_rule(a, b, y, y, masks, fit), "keep")


if __name__ == "__main__":
    unittest.main()
