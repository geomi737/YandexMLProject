import unittest

import numpy as np
import pandas as pd
from scipy.special import softmax

from .fit import CAP, contrasts, informative, select, shortlist, weights
from .score import predict, replace_pair


class CompositionTest(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(42).normal(size=(14, 2, 4, 30))
        self.pair = shortlist(self.z)
        self.rule = {"base": 1.0, "coef": [-2.0], "cap": CAP}

    def test_pair_symmetry_and_offsets(self):
        x = contrasts(self.z, self.pair)
        np.testing.assert_allclose(-x, contrasts(self.z, self.pair[:, ::-1]))
        np.testing.assert_allclose(
            x,
            contrasts(self.z + np.arange(4)[None, None, :, None], self.pair),
            atol=1e-10,
        )
        with self.assertRaises(ValueError):
            contrasts(self.z, self.pair[:, [1, 1]])

    def test_unrelated_pair_unchanged(self):
        ref = softmax(-self.z.mean((1, 2)), axis=1)
        _, _, out, match = predict(self.z, ref, self.rule)
        self.assertFalse(match.any())
        np.testing.assert_array_equal(ref, out)

    def test_order_and_cap(self):
        ref = np.ones((len(self.z), 30))
        np.put_along_axis(ref, self.pair, 12, axis=1)
        ref /= ref.sum(1, keepdims=True)
        p = replace_pair(ref, self.pair, np.full(len(ref), -0.1))
        _, _, new, match = predict(self.z, p, self.rule)
        self.assertTrue(match.all())
        np.testing.assert_allclose(new.sum(1), 1)
        np.testing.assert_array_equal(new.argmax(1), self.pair[:, 1])
        a, b = np.log(np.take_along_axis(new, self.pair, 1)).T
        self.assertAlmostEqual((a - b).min(), -0.1 - CAP)
        self.assertTrue((a - b < -0.1).all())

    def test_single_catalog_member_only(self):
        n = len(self.z)
        h = pd.DataFrame(
            dict.fromkeys(["Id", "bouquet_id", "image_path", "sha256"], range(n))
        )
        h["fold"] = 1
        allowed = np.zeros((n, 30), dtype=bool)
        allowed[0, self.pair[0]] = True
        allowed[1, self.pair[1, 1]] = True
        df, _ = informative(h, allowed, self.z)
        self.assertEqual(df.Id.tolist(), [1])
        self.assertEqual(df.species.item(), self.pair[1, 1])

    def test_weight_and_split(self):
        df = pd.DataFrame(
            {
                "species": [1, 1, 1, 2],
                "bouquet_id": [1, 1, 2, 3],
                "fold": [1, 2, 1, 2],
                "Id": range(4),
            }
        )
        np.testing.assert_allclose(weights(df), [0.125, 0.125, 0.25, 0.5])
        df["image_path"] = df["sha256"] = df.Id
        with self.assertRaises(ValueError):
            select(df, np.ones((4, 18)))


if __name__ == "__main__":
    unittest.main()
