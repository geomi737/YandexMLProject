import unittest

import numpy as np
import pandas as pd

from flower_rethink.train import frames

from .adapt import BUDGET, draws
from .curate import MANIFEST, validate
from .extract import descriptor
from .match import features, retrieval
from .score import comparison
from .search import best, grid, intersection, iou


class RepeatTests(unittest.TestCase):
    def test_grid_disjoint_and_bounded(self):
        source = np.array([40, 40, 90, 120])
        windows = grid((211, 182), source)
        self.assertGreater(len(windows), 100)
        self.assertEqual(intersection(windows, source).max(), 0)
        self.assertTrue((windows[:, 2:] <= [211, 182]).all())
        chosen = windows[best(np.arange(len(windows)), windows, 8)]
        self.assertLessEqual(np.triu(iou(chosen, chosen), 1).max(), 0.25)

    def test_similarities_are_symmetric(self):
        a = descriptor(np.zeros((48, 48, 3), np.uint8))
        b = descriptor(np.full((48, 48, 3), 255, np.uint8))
        bank = {k: np.stack([a[k], b[k]]) for k in a}
        boxes = pd.DataFrame(
            [[0, 1, 55, 61], [1, 1, 91, 114]],
            columns=["left", "top", "right", "bottom"],
        )
        links = pd.DataFrame({"i": [0, 1], "j": [1, 0]})
        x = features(boxes, links, bank)
        np.testing.assert_allclose(x[0], x[1], atol=1e-8)

    def test_rival_is_a_different_species(self):
        links = pd.DataFrame(
            {"i": [0, 1, 2], "j": [4] * 3, "Target_a": [1, 1, 0], "Target_b": [-1] * 3}
        )
        self.assertTrue(retrieval(links, [0.95, 0.94, 0.18]).accept.item())
        self.assertFalse(retrieval(links, [0.95, 0.94, 0.7]).accept.item())

    def test_provenance(self):
        frame = pd.read_csv(MANIFEST)
        validate(frame)
        for col, value in (
            ("fold", 0),
            ("image_path", "wrong.jpg"),
            ("left", -1),
            ("Target", 30),
        ):
            corrupt = frame.copy()
            corrupt.loc[0, col] = value
            with self.subTest(col=col), self.assertRaises((ValueError, AssertionError)):
                validate(corrupt)

    def test_matching_labels_and_parents(self):
        tr, va, _ = frames(0)
        extra = pd.read_csv(MANIFEST)
        self.assertFalse(set(extra.bouquet_id) & set(va.bouquet_id))
        a, b = draws(tr, extra, BUDGET)
        self.assertEqual(tuple(a.shape), (BUDGET, 24))
        self.assertTrue((a[:, :20] == b[:, :20]).all())
        self.assertTrue((a[:, -4:] < len(tr)).all())
        self.assertTrue((b[:, -4:] >= len(tr)).all())
        self.assertEqual(len(b[:, -4:].unique()), len(extra))
        for k in ["Target", "fold", "bouquet_id"]:
            lookup = np.r_[tr[k], extra[k]]
            np.testing.assert_array_equal(lookup[a.numpy()], lookup[b.numpy()])

    def test_equal_ensemble(self):
        rng = np.random.default_rng(42)
        cache = {"ids": np.arange(10)}
        for a in ("repeat", "template"):
            for b in ("region", "global"):
                cache[a + "_" + b] = rng.normal(size=(10, 12, 30))
        models = comparison(cache, pd.DataFrame({"Target": np.arange(30)}))
        for a in ("template", "repeat"):
            np.testing.assert_allclose(
                models[a], (models[a + "_region"] + models[a + "_global"]) / 2
            )
            np.testing.assert_allclose(models[a].sum(1), 1)


if __name__ == "__main__":
    unittest.main()
