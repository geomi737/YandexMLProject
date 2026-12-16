import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from .bags import bag_loss, build_groups
from .harvest import select
from .prepare import windows
from .score import standalone_scores
from .train import (
    PatchNet,
    competing_labels,
    form_map,
    local_ce,
    plan,
    shift,
    whitening,
)


class PatchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.tr = pd.DataFrame(
            {
                "Id": ["a", "b", "c", "d"],
                "bouquet_id": ["q", "q", "r", "r"],
                "Target": [0, 1, 1, 2],
                "fold": [1, 1, 2, 2],
                "object_type": ["bud", "flower", "bud", "bud"],
            }
        )
        self.names = pd.DataFrame(
            {"Target": range(30), "label_id": [f"class{i}" for i in range(30)]}
        )
        self.catalog = pd.DataFrame(0, columns=self.names.label_id, index=["q", "r"])
        self.catalog.loc["q", "class3"] = 1
        self.catalog["bouquet_id"] = self.catalog.index
        self.candidates = pd.DataFrame(
            {
                "Id": [
                    "new_q_0",
                    "new_q_1",
                    "new_q_2",
                    "new_r_0",
                    "new_r_1",
                    "new_r_2",
                ],
                "bouquet_id": ["q"] * 3 + ["r"] * 3,
                "fold": [1] * 3 + [2] * 3,
                "source": "fresh",
            }
        )

    def test_sampling_matches_across_modes(self):
        for a, b in zip(plan(self.tr, 10, 9), plan(self.tr, 10, 9), strict=True):
            torch.testing.assert_close(a, b)
        self.assertEqual(plan(self.tr, 10, 9)[2][-1], 1)

    def test_ba_ignores_absent_species_even_when_predicted(self):
        frame = self.tr.assign(
            fold=0,
            dataset_tag=["standard", "standard", "standard", "new_bouquet"],
            guess=[0, 1, 29, 1],
        )
        with TemporaryDirectory() as path:
            scores = standalone_scores(frame, ["guess"], Path(path)).set_index("subset")
        self.assertEqual(scores.loc["standard", "classes"], 2)
        self.assertAlmostEqual(scores.loc["standard", "ba"], 0.75)
        self.assertAlmostEqual(scores.loc["new_bouquet", "ba"], 0.0)
        self.assertAlmostEqual(scores.loc["all", "ba"], 0.5)

    def test_rare_forms_merge_only_within_species(self):
        idx, parent, _ = form_map(self.tr)
        torch.testing.assert_close(parent[idx], torch.tensor([0, 1, 1, 2]))
        self.assertEqual(idx[1], idx[2])

    def test_same_bouquet_only_and_no_mixed_negatives(self):
        mask = competing_labels(self.tr)
        self.assertEqual(mask[0].nonzero().flatten().tolist(), [0, 1])
        target = torch.eye(30)[:1]
        z = torch.zeros_like(target)
        self.assertAlmostEqual(
            local_ce(z, target, mask[:1], z).item(), np.log(2), places=5
        )
        self.assertEqual(local_ce(z, target, mask[:1], target.roll(1, 1)).item(), 0)

    def test_bag_order_and_offsets(self):
        x = torch.randn(16, 30, requires_grad=True)
        target = torch.eye(30)[:2]
        loss = bag_loss(x, target)
        rev = x.reshape(2, 8, 30).flip(1).reshape_as(x)
        torch.testing.assert_close(loss, bag_loss(rev + torch.randn(16, 1), target))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_donors_outside_training_rejected(self):
        for col, value in [
            ("bouquet_id", "outside"),
            ("fold", 0),
            ("Id", "new_other_4"),
        ]:
            bad = self.candidates.copy()
            bad.loc[0, col] = value
            with self.assertRaises(ValueError):
                build_groups(self.tr, bad, self.catalog, self.names)

    def test_weak_composition_vote_and_cap(self):
        rows, pools, weight = build_groups(
            self.tr, self.candidates, self.catalog, self.names
        )
        self.assertAlmostEqual(weight[0, 3], 0.35)
        p = np.zeros((6, 4, 30))
        p[:3, :, 3] = 1
        p[3, :, 3] = 1  # species is not listed for r
        p[4, :, 1] = 1
        p[5, :, 2] = 1
        p[5, 0, :] = p[4, 0, :]  # one teacher view disagrees
        chosen, soft = select(rows, p, pools, weight)
        self.assertEqual(chosen.Id.tolist(), ["new_q_0", "new_q_1", "new_r_1"])
        np.testing.assert_array_equal(soft.argmax(1), [3, 3, 1])

    def test_both_polarities_and_gradients(self):
        rgb = torch.randint(0, 256, (4, 32, 32, 3), dtype=torch.uint8)
        filters = whitening(rgb)
        torch.testing.assert_close(filters[:12], -filters[12:])
        net = PatchNet(filters, torch.arange(31) % 30)
        x = torch.randn(3, 3, 80, 80)
        z, aux = net(x, True)
        self.assertEqual(z.shape, (3, 30))
        self.assertEqual(aux[1].shape, (3, 31))
        z.mean().backward()
        self.assertTrue(all(torch.isfinite(w.grad).all() for w in net.parameters()))

    def test_paired_initial_logits_before_optimization(self):
        x = torch.randn(4, 3, 80, 80)
        filters = torch.randn(24, 3, 2, 2)
        parent = torch.arange(30)
        torch.manual_seed(431)
        flat = PatchNet(filters, parent).eval()
        torch.manual_seed(431)
        deep = PatchNet(filters, parent, deep=True).eval()
        with torch.no_grad():
            torch.testing.assert_close(
                flat(x, False)[0], deep(x, False)[0], rtol=0, atol=0
            )

    def test_dense_stem_is_average_of_four_shifted_activations(self):
        x = torch.randn(3, 3, 80, 80)
        filters = torch.randn(24, 3, 2, 2)
        flat = PatchNet(filters, torch.arange(30)).eval()
        dense = PatchNet(filters, torch.arange(30), dense=True).eval()
        dense.load_state_dict(flat.state_dict())
        with torch.no_grad():
            grids = [
                flat.body[0](torch.nn.functional.conv2d(shift(x, d), filters, stride=2))
                for d in [(0, 0), (0, 1), (1, 0), (1, 1)]
            ]
            h = flat.body[1:](torch.stack(grids).mean(0)).flatten(2)
            expected = flat.species(torch.cat((h.mean(2), h.amax(2)), dim=1))
            torch.testing.assert_close(dense(x, False)[0], expected)

    def test_patch_origin_does_not_wrap(self):
        x = torch.arange(16).reshape(1, 1, 4, 4).float()
        self.assertIs(shift(x, (0, 0)), x)
        z = shift(x, (1, 1))
        torch.testing.assert_close(z[:, :, :3, :3], x[:, :, 1:, 1:])
        self.assertEqual(z[0, 0, 3, 3].item(), 10)
        with self.assertRaises(ValueError):
            shift(x, (2, 0))

    def test_rebuilt_windows_are_valid_and_deterministic(self):
        boxes = np.array([[10, 10, 75, 60], [31, 31, 100, 100]])

        def replay():
            return list(windows(200, 150, boxes, np.random.default_rng(832)))

        draws = replay()
        self.assertTrue(draws)
        self.assertEqual(draws, replay())
        for _, (left, top, right, bottom) in draws:
            self.assertTrue(0 <= left < right <= 200 and 0 <= top < bottom <= 150)


if __name__ == "__main__":
    unittest.main()
