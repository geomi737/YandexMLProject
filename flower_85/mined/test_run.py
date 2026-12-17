import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..regions import RegionNet
from .mine import BOX, select
from .rebuild import verified
from .score import choices, transfer
from .train import CrossScale, paired_loss, reviewed, sample, signature, stem


def examples():
    return pd.DataFrame(
        {
            "Id": [f"label{i}" for i in range(60)],
            "Target": np.arange(60) % 30,
            "bouquet_id": np.arange(60),
            "image_path": [f"path{i}" for i in range(60)],
            "dataset_tag": ["standard"] * 30 + ["new_bouquet"] * 30,
            "fold": [1] * 30 + [2] * 30,
            "x_min": 0,
            "y_min": 0,
            "x_max": 20,
            "y_max": 20,
        }
    )


def extra_crops(tr):
    part = tr.iloc[:30].copy()
    return part.assign(template=part.Id, Id="extra_" + part.Id)


class MinedTest(unittest.TestCase):
    def test_training_sets_have_unique_sources_and_files(self):
        used = set()
        for later, count, parents in [(False, 425, 290), (True, 15, 14)]:
            groups = verified(later)
            self.assertEqual(len(groups), parents)
            rows = [r for part in groups.values() for r in part]
            self.assertEqual(len(rows), count)
            hashes = {r["sha256"] for r in rows}
            self.assertEqual(len(hashes), count)
            self.assertFalse(used & hashes)
            used.update(hashes)

    def test_review_only_replaces_rejected_slots(self):
        tr = examples()
        extra = extra_crops(tr).assign(sha256=["sha" + str(i) for i in range(30)])
        plan = sample(tr, extra, 80)
        a, b, params = plan
        review = extra.assign(decision=["keep", "skip"] * 15)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.csv"
            review.iloc[::-1].to_csv(path, index=False)
            (base, clean, p), meta = reviewed(plan, extra, len(tr), path)
            self.assertEqual(meta["retained"], 15)
            np.testing.assert_array_equal(params, p)
            np.testing.assert_array_equal(a, base)
            np.testing.assert_array_equal(
                clean, np.where((b >= 60) & (b % 2 == 1), a, b)
            )
            review.iloc[1:].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                reviewed(plan, extra, len(tr), path)

    def test_strict_filter(self):
        boxes = [
            [30, 30, 50, 50],  # valid
            [30, 30, 50, 50],  # duplicate
            [3, 3, 7, 7],  # center inside label but low IoU
            [0, 0, 26, 26],  # overlaps label
            [60, 60, 80, 80],  # different species
            [90, 90, 110, 110],  # no patch support
            [120, 120, 140, 140],  # no agreement
            [150, 150, 170, 170],  # low confidence
        ]
        frame = pd.DataFrame(boxes, columns=BOX).assign(
            bouquet_id=0, Id=np.arange(len(boxes))
        )
        z = np.zeros((len(boxes), 6, 30))
        z[:, :, 0] = 9
        z[4, :, 1] = z[5, 4:, 1] = z[6, 1, 1] = 20
        z[7, :, 0] = 1
        extra = select(examples(), frame, z)
        self.assertEqual(extra.Id.to_list(), [0])
        self.assertEqual(extra.template.to_list(), ["label0"])

    def test_paired_examples_and_coverage(self):
        tr = examples()
        extra = extra_crops(tr)
        plan = sample(tr, extra, 80)
        self.assertEqual(signature(plan), signature(sample(tr, extra, 80)))
        a, b, _ = plan
        both = pd.concat([tr, extra], ignore_index=True)
        for key in ["Target", "dataset_tag", "bouquet_id", "image_path", "fold"]:
            np.testing.assert_array_equal(
                both[key].to_numpy()[a], both[key].to_numpy()[b]
            )
        np.testing.assert_array_equal(a[:, :20], b[:, :20])
        self.assertEqual(set(b[:, -4:].ravel()), set(range(60, 90)))
        self.assertTrue((a[:, 12:16] != a[:, -4:]).all())
        np.testing.assert_array_equal(a[:, 12:16] % 30, a[:, -4:] % 30)
        with self.assertRaises(AssertionError):
            sample(tr, extra.assign(fold=0), 80)

    def test_contrastive_loss(self):
        labels = torch.tensor([1] * 24)
        logits = torch.randn(24, 30, requires_grad=True)
        feats = torch.randn(24, 24, requires_grad=True)
        loss = paired_loss(logits, feats, labels)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(feats.grad, torch.zeros_like(feats))

    @torch.no_grad()
    def test_original_scores_before_training(self):
        net = RegionNet().eval()
        head = CrossScale(net).eval()
        backbone = stem(net)
        for size in (96, 112):
            x = torch.randn(1, 3, size, size)
            pred, desc = head(backbone(x))
            self.assertEqual(desc.shape, (1, 48 * 48))
            torch.testing.assert_close(pred, net(x))

    def test_identical_models_do_not_change_reference(self):
        tr = examples()
        plan = sample(tr, extra_crops(tr), 80)
        p = choices(tr, plan, np.zeros((2, 3, 6, 30)))
        ref = np.arange(1, 61).reshape(2, 30).astype(float)
        ref /= ref.sum(1, keepdims=True)
        actual = transfer(ref, p)
        np.testing.assert_allclose(actual["mined_delta25"], ref)
        for val in actual.values():
            np.testing.assert_allclose(val.sum(1), 1)
