"""Small deterministic tests without GPU or saved models."""

import unittest

import numpy as np
import pandas as pd
import torch

from .dneval import candidates, representations
from .dntrain import SIZE, B, P, batch_data, mixed_targets, sample
from .train import AUX, REAL, mix_images, schedule, verify


class Examples:
    targets = range(30)

    def __getitem__(self, i):
        return torch.full((3, SIZE, SIZE), float(i)), i


class ProtocolTests(unittest.TestCase):
    def test_pseudo_origin(self):
        tr = pd.DataFrame({"bouquet_id": ["b1"], "fold": [2], "image_path": ["one"]})
        va = pd.DataFrame({"bouquet_id": ["b0"], "fold": [0], "image_path": ["zero"]})
        ps = pd.DataFrame(
            {
                "Id": ["p2_f0_b1_3"],
                "bouquet_id": ["b1"],
                "source_fold": [2],
                "attempt": [3],
                "image_path": ["one"],
                "Target": [11],
            }
        )
        meta = {"val_fold": 0, "total_selected": 1}
        verify(tr, va, ps, meta)
        for edit in [
            {"bouquet_id": "b0", "Id": "p2_f0_b0_3"},
            {"image_path": "zero"},
            {"image_path": "wrong"},
            {"source_fold": 1},
            {"attempt": 2},
            {"Target": 30},
        ]:
            with self.subTest(**edit), self.assertRaises((ValueError, AssertionError)):
                verify(tr, va, ps.assign(**edit), meta)

    def test_schedule(self):
        tr = pd.DataFrame({"Target": np.arange(30)})
        args = tr, tr, 20, 42
        ids, _, params = schedule(*args)
        self.assertTrue(torch.equal(ids, schedule(*args)[0]))
        self.assertTrue((ids[:, :REAL] < len(tr)).all())
        self.assertTrue((ids[:, -AUX:] >= len(tr)).all())
        self.assertTrue((params[-2:, :2] == torch.tensor([1, 0])).all())
        self.assertTrue(torch.equal(sample(tr, B, 43, 2), sample(tr, B, 43, 2)))

    def test_clipped_cutmix(self):
        x = torch.arange(2.0)[:, None, None, None].expand(2, 1, 4, 4)
        params = torch.tensor([0.1, 1, -0.5, 0.25, 0.5, 0.75])
        a, b = mix_images(x, torch.eye(2), params, (torch.arange(4) + 0.5) / 4)
        self.assertEqual(a[0].sum(), 4)
        torch.testing.assert_close(b[:, 1], a.mean((1, 2, 3)))

    def test_dn_labels_and_pixels(self):
        ds = Examples()
        ix, jx = torch.arange(B), torch.arange(P)
        for use_mix in (True, False):
            for seed in range(6):
                x, y, perm, lam = batch_data(
                    ds, ds, ix, jx, use_mix, np.random.default_rng(seed)
                )
                main, aux = mixed_targets(y, ix % 6, perm, lam)
                torch.testing.assert_close(
                    main @ torch.arange(30.0), x[:B].mean((1, 2, 3))
                )
                torch.testing.assert_close(aux, main.view(B, 5, 6).sum(1))
                torch.testing.assert_close(x[B:].mean((1, 2, 3)), jx.float())
                if not use_mix:
                    self.assertEqual(lam, 1.0)
                    self.assertTrue(torch.equal(perm, ix))

    def test_dn_inference(self):
        x = torch.rand(2, 3, 112, 112)
        views = list(representations(x))
        self.assertEqual([v.size(2) for v in views], [112] * 4 + [96] * 2)
        for first, second in zip(views[::2], views[1::2], strict=True):
            torch.testing.assert_close(first.flip(3), second)
        tr = pd.DataFrame({"Target": np.arange(30), "object_type": np.arange(30) % 6})
        z = np.zeros((2, 6, 36))
        z[:, :, 31] = 9
        ref = np.ones((2, 30)) / 30
        pred = candidates(tr, z, ref)
        for p in pred.values():
            np.testing.assert_allclose(p.sum(1), 1.0)
        self.assertEqual(pred["priority05_s35"][0].argmax(), 1)
        np.testing.assert_allclose(pred["ref75_dn25_prior025"], ref)
        with self.assertRaises(ValueError):
            candidates(tr, z[:, :5], ref)


if __name__ == "__main__":
    unittest.main()
