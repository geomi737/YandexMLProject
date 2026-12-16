"""Contract tests for the two original-label training arms."""

import unittest

import numpy as np
import pandas as pd
import torch

from .region_eval import decisions, views
from .regions import EPOCHS, SIZE, STEPS, RegionNet, plan, splice, transform


class RegionTests(unittest.TestCase):
    def test_patch_labels_track_the_donor(self):
        x = torch.zeros(2, 3, 32, 32)
        x[1] = 1
        valid = torch.ones(2, 1, 32, 32)
        valid[1, :, :, :8] = 0
        t = torch.eye(2)
        pos = (torch.arange(32) + 0.5) / 32
        for use_cut in [0.0, 1.0]:
            with self.subTest(cut=use_cut):
                result, y, tile = splice(
                    x,
                    valid,
                    t,
                    torch.tensor([0.6, use_cut, -0.5, 0.25, 0.5, 0.75]),
                    pos,
                )
                torch.testing.assert_close(y[:, 1], result.mean((1, 2, 3)))
                self.assertEqual(tile.shape, (2, 2, 4, 4))
                local = torch.nn.functional.avg_pool2d(result[:, 0:1], 8)
                torch.testing.assert_close(tile[:, 0], 1 - local[:, 0])
                self.assertEqual(tile[:, 1, :, 0].sum(), 0)
                torch.testing.assert_close(tile[:, 1, :, 1:], local[:, 0, :, 1:])

    @torch.no_grad()
    def test_local_grid(self):
        x = torch.zeros(1, 4, SIZE, SIZE)
        x[:, 3] = 255
        val, mask = transform(x, torch.zeros(1, 12), torch.zeros(1, 4, 1, 1))
        torch.testing.assert_close(mask, torch.ones_like(mask))
        net = RegionNet().eval()
        global_only = net(val)
        pred, tile = net(val, regions=True)
        torch.testing.assert_close(global_only, pred)
        self.assertEqual(tile.shape, (1, 30, SIZE // 8, SIZE // 8))
        self.assertEqual(pred.shape, (1, 30))

    def test_mixing_ends_at_740(self):
        tr = pd.DataFrame({"Target": np.arange(30)})
        first = plan(tr, 1)
        repeated = plan(tr, 1)
        for a, b in zip(first, repeated, strict=True):
            self.assertTrue(torch.equal(a, b))
        *_, mix = plan(tr, EPOCHS)
        boundary = (EPOCHS - 60) * STEPS
        self.assertFalse((mix[:boundary, 0] == 1).all())
        self.assertTrue((mix[boundary:, :2] == torch.tensor([1, 0])).all())

    def test_views_and_equal_mixture(self):
        x = torch.arange(SIZE * SIZE).float().view(1, 1, SIZE, SIZE)
        raw = list(views(x))
        self.assertEqual([v.shape[-1] for v in raw], [112] * 4 + [96] * 4 + [128] * 4)
        for v, w in zip(raw[::2], raw[1::2], strict=True):
            torch.testing.assert_close(v, w.flip(-1))
        tr = pd.DataFrame({"Target": np.arange(30)})
        z = np.zeros((2, 12, 30))
        z[:, :, 4] = 1
        p = decisions(tr, z, -z)
        np.testing.assert_array_equal(p["equal12"], (p["global12"] + p["region12"]) / 2)
        np.testing.assert_allclose(p["equal12"].sum(1), 1)
        with self.assertRaises(ValueError):
            decisions(tr, z, z[:, :6])


if __name__ == "__main__":
    unittest.main()
