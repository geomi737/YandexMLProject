import unittest

import numpy as np
import pandas as pd
import torch

from ..dense.model import build
from .bouquets import choose, repeats
from .consensus import decide
from .context import stable_weights
from .scale import adjust, fit, select
from .score import corrections
from .train import MASS, Head, schedule, weights


def example():
    y = np.arange(30)
    return pd.DataFrame(
        {
            "Target": np.concatenate([y, y, y]),
            "dataset_tag": ["standard"] * 30
            + ["new_bouquet"] * 30
            + ["standard", "new_bouquet"] * 15,
        }
    )


class SpecializationTest(unittest.TestCase):
    def test_bouquet_counts_and_screen(self):
        frame = example().assign(fold=1, bouquet_id=[0] * 60 + [1] * 30)
        np.testing.assert_allclose(repeats(frame), np.log(1.5))
        scores = pd.DataFrame(
            [
                ["all", 0, 1, 0.4, 0.7],
                ["all", 0, 2, 0.5, 0.7],
                ["all", 1, 1, 0.1, 0.8],
                ["all", 1, 2, 0.51, 0.8],
                ["std", -1, 1, 0.3, 0.6],
                ["std", -1, 2, 0.4, 0.7],
            ],
            columns=["source", "beta", "fold", "loss", "ba"],
        )
        self.assertIsNone(choose(scores))
        scores.loc[4, "ba"] = 0.75
        self.assertEqual(choose(scores), ("std", -1))

    def test_context_projection_matches_direct_solve(self):
        rng = np.random.default_rng(42)
        centers = rng.normal(size=(3, 10))
        delta = rng.normal(size=(7, 10))
        original = delta.copy()
        for alpha, w in stable_weights(centers, delta, [0, 0.1, 10]):
            gram = delta.T @ delta
            expected = np.linalg.solve(
                np.eye(10) + alpha * 10 * gram / np.trace(gram), centers.T
            ).T
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
            np.testing.assert_allclose(w, expected, atol=1e-12)
        np.testing.assert_array_equal(original, delta)

    def test_scale_null_and_unseen_types(self):
        frame = example().assign(fold=1, area=np.arange(90), object_type="flower")
        ref = np.full((2, 30), 1.0 / 30)
        aux = np.eye(6)[[2, 0]]
        area = np.array([3, 300])
        null = fit(frame, np.inf, np.inf)
        for value in adjust(ref, np.ones(2), aux, area, null).values():
            np.testing.assert_allclose(value, ref)
        result = adjust(ref, np.array([0, 1]), aux, area, fit(frame, 3, 3))
        for value in result.values():
            np.testing.assert_allclose(value[0], ref[0])
            np.testing.assert_allclose(value.sum(1), 1)

    def test_scale_rejects_outer_and_duplicate_bouquets(self):
        frame = example().assign(
            Id=np.arange(90),
            bouquet_id="same",
            image_path="same",
            fold=[1, 2] * 45,
            area=np.arange(90),
            object_type="flower",
        )
        with self.assertRaisesRegex(ValueError, "overlap"):
            select(frame)
        with self.assertRaisesRegex(ValueError, "fold"):
            fit(frame.assign(fold=0), 3, 3)

    def test_vote_limits(self):
        ref = np.array([[0.6, 0.4]] * 6)
        ref[2] = [0.7, 0.3]
        dense = np.array([[0.1, 0.9]] * 6)
        residual = dense.copy()
        residual[5] = [0.9, 0.1]
        dvotes = np.array([[1] * 5 + [0]] * 6)
        rvotes = np.array([[1] * 10 + [0] * 2] * 6)
        dvotes[3, 0] = rvotes[4, 0] = 0
        gate = np.arange(6) != 1
        models, decisions = decide(ref, dense, residual, dvotes, rvotes, gate)
        np.testing.assert_array_equal(decisions.accepted, [1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(
            models["standard_consensus"].argmax(1), [1, 0, 0, 0, 0, 0]
        )
        np.testing.assert_array_equal(models["all_consensus"][2:], ref[2:])

    def test_mass_by_species(self):
        frame = example()
        w = weights(frame)
        total = np.bincount(frame.Target, weights=w)
        tagged = np.bincount(frame.Target, weights=w * frame.dataset_tag.eq("standard"))
        np.testing.assert_allclose(total, np.bincount(frame.Target))
        np.testing.assert_allclose(tagged / total, MASS)
        with self.assertRaises(ValueError):
            weights(frame[frame.dataset_tag == "standard"])

    def test_schedule_does_not_depend_on_source(self):
        frame = example()
        a = schedule(frame, 5)
        b = schedule(frame.assign(dataset_tag="changed"), 5)
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    @torch.no_grad()
    def test_split_preserves_inference(self):
        model = build().eval()
        head = Head(model).eval()
        for size in (96, 112):
            x = torch.rand(1, 3, size, size)
            species, aux = model(x, return_aux=True)
            z = head(model.backbone.features[:-2](x))
            torch.testing.assert_close(
                z, torch.cat([species, aux["object_type"]], dim=1), rtol=0, atol=0
            )

    def test_gating(self):
        frame = example()
        p = np.full((2, 30), 1.0 / 30)
        q = p.copy()
        q[:, 0] += 0.01
        q[:, 1] -= 0.01
        gate = np.array([0.0, 1.0])
        m = corrections(frame, p, p, q, gate)
        np.testing.assert_allclose(m["source_delta"][0], p[0])
        np.testing.assert_allclose(m["source_delta"][1], q[1])
        np.testing.assert_allclose(corrections(frame, q, p, p, gate)["source_delta"], q)
        for value in m.values():
            np.testing.assert_allclose(value.sum(1), 1)


if __name__ == "__main__":
    unittest.main()
