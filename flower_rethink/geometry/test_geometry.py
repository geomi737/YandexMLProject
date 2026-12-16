import unittest

import numpy as np
import pandas as pd
from PIL import Image

from .ablate import radial_only
from .extract import SIZE, describe, spectrum
from .fit import fit_query, select
from .score import adjust


class TestGeometry(unittest.TestCase):
    def test_feature_layout_and_constant_crop(self):
        x, y, center = describe(Image.new("RGB", (43, 107), "red"))
        self.assertEqual(x.shape, (78,))
        self.assertEqual(y.shape, (225,))
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_allclose(center, (SIZE - 1) / 2, atol=1e-4)
        self.assertEqual(radial_only(y[None]).shape, (1, 36))

    def test_angular_frequency_and_quarter_turn(self):
        mid = (SIZE - 1) / 2
        yy, xx = np.mgrid[:SIZE, :SIZE] - mid
        wheel = np.cos(7 * np.arctan2(yy, xx))
        planes = np.stack([wheel, wheel, wheel]).astype(np.float32)
        a = spectrum(planes, [mid, mid])
        b = spectrum(np.rot90(planes, axes=(1, 2)), [mid, mid])
        # 12 phase coherence entries, then power bins beginning at harmonic 1.
        self.assertEqual(int(a[75 + 12 : 75 + 24].argmax()) + 1, 7)
        np.testing.assert_allclose(a, b, atol=1e-3)

    def test_no_query_pooling(self):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame({"Target": np.arange(60) % 30})
        table = pd.DataFrame(
            {
                "ring_fraction": [0, 0.5],
                "penalty": [0.15, 0.6],
                "selected": [True, True],
                "scale": [10, 12],
            }
        )
        blocks = [rng.normal(size=(64, width)) for width in (10, 30)]
        predictions = fit_query(frame, blocks, table)
        solo = fit_query(frame, [x[:61] for x in blocks], table)
        for key in predictions:
            np.testing.assert_allclose(predictions[key][:1], solo[key], atol=1e-8)

    def test_selection_rejects_outer_fold_and_split_bouquets(self):
        tr = pd.DataFrame(
            {
                "Id": ["a", "b"],
                "bouquet_id": ["q", "q"],
                "fold": [0, 1],
                "Target": [1, 2],
            }
        )
        with self.assertRaises(ValueError):
            select(tr, [])
        tr["fold"] = [1, 2]
        with self.assertRaises(ValueError):
            select(tr, [])

    def test_score_increment_is_bounded(self):
        base = np.full((1, 2), 0.5)
        p = adjust(base, np.zeros_like(base), np.array([[10.0, -10.0]]))
        np.testing.assert_allclose(np.log(p[0, 0] / p[0, 1]), 0.4)
        np.testing.assert_allclose(adjust(base, base, base), base)


if __name__ == "__main__":
    unittest.main()
