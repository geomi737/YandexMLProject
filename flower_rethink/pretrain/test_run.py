import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ..predict import round5_mix
from .compare import interval
from .metric import cross_bouquet_loss, relation_loss
from .run import augment, similarities


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_mask_excludes_self_and_other_windows_but_retains_pair(self):
        group = torch.tensor([0, 0, 1])
        z = torch.eye(3).repeat(2, 1).requires_grad_()
        scores, labels = similarities(z, group)
        self.assertEqual(labels.tolist(), [3, 4, 5, 0, 1, 2])
        self.assertEqual(scores[0].tolist(), [-10000, -10000, 0, 5, -10000, 0])
        torch.nn.functional.cross_entropy(scores, labels).backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_augment_range_and_independence(self):
        data = (
            torch.arange(96, dtype=torch.uint8).view(1, 1, 96, 1).expand(2, 96, 96, 3)
        )
        noise = torch.zeros(2, 12)
        noise[1, 2] = 1
        x = augment(data, noise)
        self.assertEqual(tuple(x.shape), (2, 3, 64, 64))
        self.assertLessEqual(x.abs().max().item(), 1)
        torch.testing.assert_close(x[0], x[1].flip(-1))
        self.assertFalse(torch.equal(x[0], x[1]))

    def test_no_positive_from_same_bouquet(self):
        y = torch.tensor([0, 0, 1])
        x = torch.eye(3, requires_grad=True)
        loss = cross_bouquet_loss(x, torch.tensor([1, 1, 2]), y)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
        self.assertAlmostEqual(
            cross_bouquet_loss(x, torch.arange(3), y).item(), np.log(2), places=5
        )

    def test_relations_ignore_translation_and_scale(self):
        x = torch.eye(4)
        teachers = [2 * x + 1, 3 * x - 1]
        self.assertAlmostEqual(
            relation_loss(x, torch.arange(4), teachers).item(), 0, places=6
        )
        self.assertEqual(
            relation_loss(x, torch.zeros(4), [torch.ones_like(x)]).item(), 0
        )

    def test_bootstrap_skips_unseen_classes(self):
        v = pd.DataFrame(
            {
                "fold": [0, 0, 1, 1],
                "bouquet_id": ["a", "a", "b", "c"],
                "Target": [0, 3, 1, 2],
            }
        )
        np.testing.assert_array_equal(
            interval(v, np.ones(4, dtype=int), trials=101), [1, 1]
        )

    def test_cache_requires_matching_id_order(self):
        te = pd.DataFrame({"Id": ["a", "b"], "Target": [2, 0]})
        base = np.eye(30)[[2, 0]]
        patch = np.eye(30)[[1, 2]]
        with TemporaryDirectory() as d:
            path = Path(d)
            te.to_csv(path / "submission_local.csv", index=False)
            np.savez(path / "winner.npz", test=base)
            np.testing.assert_allclose(
                round5_mix(te, patch, path), 0.90 * base + 0.10 * patch
            )
            with self.assertRaises(AssertionError):
                round5_mix(te.iloc[::-1], patch, path)


if __name__ == "__main__":
    unittest.main()
