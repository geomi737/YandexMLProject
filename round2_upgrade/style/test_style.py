import unittest

import numpy as np
import pandas as pd
import torch

from .replay import median_zoom, rebuild
from .score import transfer
from .train import REAL, SwapStyle, moments, plan
from .typicality import diversity


class StyleTest(unittest.TestCase):
    def setUp(self):
        self.tr = pd.DataFrame(
            {
                "Target": [0] * 4 + [1] * 4,
                "dataset_tag": ["standard", "standard", "new_bouquet", "new_bouquet"]
                * 2,
                "object_type": ["flower", "bud", "flower", "bud"] * 2,
                "difficulty": ["easy"] * 8,
                "bouquet_id": list("abcdefgh"),
            }
        )
        self.ix = torch.arange(8).repeat(10, 3)
        self.ix = torch.cat([self.ix, torch.full((10, 4), 8)], dim=1)

    def test_pairs_same_class_and_opposite_source(self):
        selected, donors = plan(self.tr, self.ix, False)
        self.assertTrue(torch.equal(selected, self.ix))
        a = self.tr.iloc[selected[:, :REAL].flatten().numpy()]
        b = self.tr.iloc[donors.flatten().numpy()]
        np.testing.assert_array_equal(a.Target, b.Target)
        self.assertTrue((a.dataset_tag.to_numpy() != b.dataset_tag.to_numpy()).all())
        self.assertTrue((a.bouquet_id.to_numpy() != b.bouquet_id.to_numpy()).all())

    def test_repeated_draws_deterministic_and_preserve_strata(self):
        ix, _ = plan(self.tr, self.ix, True)
        self.assertTrue(torch.equal(ix, plan(self.tr, self.ix, True)[0]))
        self.assertTrue(torch.equal(ix[:, REAL:], self.ix[:, REAL:]))
        self.assertTrue(torch.equal(ix // 2, self.ix // 2))
        self.assertGreater((ix % 2).sum(), (self.ix % 2).sum())

    def test_incomplete_or_leaking_donor_pool_rejected(self):
        with self.assertRaises(ValueError):
            plan(self.tr.assign(dataset_tag="standard"), self.ix, False)
        with self.assertRaises(ValueError):
            plan(self.tr.assign(bouquet_id="same"), self.ix, False)

    def test_train_changes_real_and_eval_is_identity(self):
        x = torch.zeros(28, 4, 3, 3, requires_grad=True)
        layer = SwapStyle(moments(torch.ones_like(x)), torch.arange(REAL)[None])
        self.assertIs(layer.eval()(x), x)
        self.assertEqual(layer.step, 0)
        result = layer.train()(x)
        torch.testing.assert_close(result[:REAL], torch.full_like(x[:REAL], 0.35))
        torch.testing.assert_close(result[REAL:], x[REAL:])
        result.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_updates_zero_when_identical_and_gate_off(self):
        a = np.eye(3)
        b = np.roll(a, 1, axis=1)
        models = {"control": b, "style": b, "focus": b}
        result = transfer(a, models, np.array([False, True, False]))
        np.testing.assert_allclose(result["delta25"], a, atol=1e-7)
        np.testing.assert_array_equal(result["unusual25"][[0, 2]], a[[0, 2]])
        np.testing.assert_allclose(result["unusual25"][1], (0.75 * a + 0.25 * b)[1])

    def test_candidate_stats_do_not_pool_queries(self):
        y = np.tile(np.arange(30), 2)
        sim = np.random.default_rng(42).normal(size=(62, 60))
        np.fill_diagonal(sim, -np.inf)
        expected = diversity(sim, y)
        sim[-1] += 4
        np.testing.assert_array_equal(expected[0], diversity(sim, y)[0])
        sim[0, 30] = -np.inf
        with self.assertRaises(ValueError):
            diversity(sim, y)

    def test_median_zoom_removes_per_view_logit_offsets(self):
        rng = np.random.default_rng(12)
        z = rng.normal(size=(5, 2, 3, 4, 30))
        prior = np.linspace(0, 1, 30)
        offset = rng.normal(size=(*z.shape[:-1], 1))
        base = median_zoom(z, prior)
        np.testing.assert_allclose(base, median_zoom(z + offset, prior))
        np.testing.assert_allclose(base.sum(1), 1)

    def test_uniform_branches_are_unchanged(self):
        base = np.full((2, 30), 1 / 30)
        result = rebuild(base, base, base, np.array([[-0.4], [0.4]]))
        np.testing.assert_allclose(result, base)


if __name__ == "__main__":
    unittest.main()
