"""CPU checks with synthetic crops, no training data or checkpoints required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch

from .data import split
from .evaluate import evaluate
from .model import build, outside_box
from .predict import csv_name
from .train import adjust_sharpness, augment, save_models, sharpness_factors


class TestPyramid(unittest.TestCase):
    def test_paired_checkpoints_share_architecture_but_not_csv_name(self):
        args = SimpleNamespace(
            seed=137,
            size=96,
            fold=0,
            steps=25600,
            batch=24,
            lr=0.0015,
            sharpness=0.5,
            pair_sharpness=True,
            smoke=False,
        )
        keys = ["pyramid_box", "pyramid_box_sharpness"]
        nets = {key: torch.nn.Linear(2, 1) for key in keys}
        with TemporaryDirectory() as tmp:
            specs = save_models(
                args, nets, dict.fromkeys(keys, "same"), Path(tmp), 3200
            )
            for key in keys:
                saved = torch.load(Path(tmp) / (key + ".pt"), weights_only=True)
                self.assertEqual(saved["spec"], specs[key])
                self.assertEqual(specs[key]["model"], "pyramid_box")
                self.assertEqual(specs[key]["steps"], 3200)
                self.assertEqual(specs[key]["schedule_steps"], 25600)
        plain, varied = (specs[k] for k in keys)
        self.assertEqual(plain["sharpness"], 0)
        self.assertEqual(varied["sharpness"], 0.5)
        self.assertIn("sharpness_p0.5", csv_name(varied))
        old = {k: v for k, v in plain.items() if k != "sharpness"}
        self.assertEqual(csv_name(plain), csv_name(old))
        self.assertNotEqual(csv_name(plain), csv_name(varied))

    def test_initialization_and_gradients(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        a = build("pyramid", 137)
        b = build("pyramid_box", 137)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        logits, attention = b(torch.randn(3, 3, 96, 96))
        self.assertEqual(logits.shape, (3, 30))
        self.assertEqual(attention.shape, (3, 1, 12, 12))
        torch.testing.assert_close(attention, torch.full_like(attention, 1 / 144))
        ce = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 7, 23]))
        box = torch.zeros(3, 1, 96, 96)
        box[0, :, :48] = 1
        for loss in (ce, outside_box(attention, box)):
            (grad,) = torch.autograd.grad(loss, b.score.weight, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_only_annotated_crops_contribute(self):
        attention = torch.full((2, 1, 2, 2), 0.25, requires_grad=True)
        box = torch.zeros(2, 1, 8, 8)
        self.assertEqual(outside_box(attention, box).item(), 0)
        box[0, :, :4, :4] = 1
        loss = outside_box(attention, box)
        self.assertEqual(loss.item(), 0.75)
        loss.backward()
        self.assertEqual(attention.grad[1].abs().sum().item(), 0)

    def test_rgb_and_box_share_geometry(self):
        batch = torch.zeros(2, 4, 32, 32, dtype=torch.uint8)
        batch[:, :, 2:20, 6:11] = 255
        draws = torch.linspace(0, 1, 16).view(8, 2)
        draws[5:] = 0.5  # Disable colour changes without disabling the warp.
        with patch("torch.rand", return_value=draws):
            rgb, box = augment(batch)
        self.assertFalse(torch.equal(box, batch[:, 3:] / 255))
        torch.testing.assert_close((rgb + 1) / 2, box.expand_as(rgb))

    def test_sharpness_sampling_is_reproducible_and_isolated(self):
        state = torch.get_rng_state()
        factors = sharpness_factors(256, 16, 137, 1.0)
        self.assertEqual(factors.shape, (256, 16))
        self.assertEqual(factors.device.type, "cpu")
        self.assertEqual(factors.dtype, torch.float32)
        self.assertTrue(torch.equal(factors, sharpness_factors(256, 16, 137, 1.0)))
        self.assertFalse(torch.equal(factors, sharpness_factors(256, 16, 138, 1.0)))
        self.assertTrue(((0.5 <= factors) & (factors <= 1.75)).all())
        for side in (factors < 1, factors > 1):
            self.assertAlmostEqual(side.float().mean().item(), 0.5, delta=0.04)
        self.assertTrue((sharpness_factors(4, 8, 137, 0.0) == 1).all())
        mixed = sharpness_factors(256, 16, 137, 0.25)
        self.assertAlmostEqual((mixed != 1).float().mean().item(), 0.25, delta=0.04)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_sharpness_contrast_identity_and_range(self):
        factors = torch.tensor([0.5, 1.0, 1.75])
        flat = torch.full((3, 3, 16, 16), 0.25)
        torch.testing.assert_close(adjust_sharpness(flat.clone(), factors), flat)
        edge = flat.clone()
        edge[:, :, :, :8] = -0.25
        out = adjust_sharpness(edge.clone(), factors)
        self.assertTrue(torch.equal(out[1], edge[1]))
        contrast = out[:, 0, 8, 8] - out[:, 0, 8, 7]
        self.assertTrue((contrast.diff() > 0).all())
        self.assertTrue((adjust_sharpness(edge * 4, factors).abs() <= 1).all())

    def test_sharpness_changes_only_rgb_after_warp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(137)
            batch = torch.randint(256, (3, 4, 24, 24), dtype=torch.uint8)
            factors = torch.tensor([0.5, 1.0, 1.75])
            before = torch.get_rng_state()
            rgb, box = augment(batch)
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            changed, mask = augment(batch, factors)
            self.assertTrue(torch.equal(torch.get_rng_state(), after))
            self.assertTrue(torch.equal(box, mask))
            torch.testing.assert_close(changed, adjust_sharpness(rgb, factors))

    def test_split_rejects_shared_bouquet_and_shared_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train.csv").write_text("Id,Target,fold\na,1,0\nb,2,1\n")
            (root / "train_attributes.csv").write_text(
                "Id,dataset_tag\na,standard\nb,standard\n"
            )
            (root / "train_bouquet_composition.csv").write_text(
                "bouquet_id,image_path,width,height\nx,p.jpg,8,8\ny,p.jpg,8,8\n"
            )
            for bouquet, conflict in (("x", "bouquet_id"), ("y", "image_path")):
                (root / "train_crop_bouquets.csv").write_text(
                    "Id,bouquet_id,x_min,y_min,x_max,y_max\n"
                    f"a,x,0,0,4,4\nb,{bouquet},4,4,8,8\n"
                )
                with self.assertRaisesRegex(ValueError, conflict):
                    split(root, 0)

    def test_absent_classes_and_existing_outputs(self):
        frame = pd.DataFrame(
            {
                "Id": list("abc"),
                "bouquet_id": ["x", "x", "y"],
                "fold": 0,
                "dataset_tag": "standard",
                "Target": [0, 0, 1],
                "pyramid": [0, 2, 1],
                "pyramid_box": [0, 0, 1],
            }
        )
        models = ["pyramid", "pyramid_box"]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            existing = out / "changed_ids.csv"
            existing.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                evaluate(frame, models, out)
            self.assertEqual(existing.read_bytes(), b"keep")
            self.assertEqual(list(out.iterdir()), [existing])
            existing.unlink()
            scores, pairs = evaluate(frame, models, out)
            base = scores[scores.model == "pyramid"].set_index("subset")
            self.assertEqual(base.at["standard", "classes"], 2)
            self.assertEqual(base.at["standard", "ba"], 0.75)
            self.assertTrue(pd.isna(base.at["new_bouquet", "ba"]))
            self.assertEqual(pairs.set_index("subset").at["standard", "gain"], 0.25)
            classes = pd.read_csv(out / "per_class.csv")
            self.assertTrue(classes.loc[classes.support == 0, "recall"].isna().all())
