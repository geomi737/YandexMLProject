"""Synthetic tests for the nonlinear team recipe and validation isolation."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from .guard import propose
from .team.priority import correct, membership


class PriorityTest(unittest.TestCase):
    def test_priority_then_prior(self):
        tr = pd.DataFrame(
            {"Target": [0] * 20 + [1] * 10, "type_id": [2] * 19 + [1] + [3] * 10}
        )
        stats = membership(tr)
        self.assertTrue(stats[0][0, 1])
        self.assertFalse(stats[0][1, 1])
        p = np.zeros((1, 30))
        p[0, :2] = [0.5, 0.5]
        aux = np.array([[0, 0.8, 0, 0.2, 0, 0]])
        out = correct(p, aux, stats)
        self.assertAlmostEqual(out.sum(), 1.0)
        self.assertAlmostEqual(out[0, 0] / out[0, 1], 1.4 * 2 ** (-0.875))
        np.testing.assert_allclose(correct(p, aux, stats, alpha=0, s=0), p)

    def test_guard_vetoes_weak_or_split_votes(self):
        p = np.array(
            [[0.2, 0.7, 0.1], [0.31, 0.59, 0.1], [0.15, 0.7, 0.15], [0.3, 0.5, 0.2]]
        )
        q = p.copy()
        q[2] = [0.65, 0.3, 0.05]
        result = propose(
            list("abcd"),
            np.array([0, 0, 0, 1]),
            {
                "fixed": np.pad(p, ((0, 0), (0, 27))),
                "challenger": np.pad(q, ((0, 0), (0, 27))),
            },
        )
        self.assertEqual(result.local_consensus.tolist(), [True, False, False, False])

    def test_team_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = np.array(list("abcdef"))
            y = np.tile([0, 1], 3)
            folds = np.repeat(np.arange(3), 2)
            pd.DataFrame({"Id": ids, "fold": folds, "Target": y}).to_csv(
                root / "train.csv", index=False
            )
            pd.DataFrame({"Id": ids, "bouquet_id": folds}).to_csv(
                root / "train_crop_bouquets.csv", index=False
            )
            pd.DataFrame({"Id": ids, "object_type": ["flower", "bud"] * 3}).to_csv(
                root / "train_attributes.csv", index=False
            )
            pd.DataFrame({"Id": ["g", "h"]}).to_csv(root / "test.csv", index=False)
            pd.DataFrame({"Id": ["g", "h"], "Target": [0, 1]}).to_csv(
                root / "ref.csv", index=False
            )
            for name in ("r18", "dn121"):
                np.savez(
                    root / f"{name}.npz",
                    ids=ids,
                    fold=folds,
                    probs=np.eye(30)[y],
                    aux=np.eye(6)[2 - y],
                    test_ids=np.array(["h", "g"]),
                    test_probs=np.eye(30)[[1, 0]],
                    test_aux=np.eye(6)[[1, 2]],
                )
            out = root / "result"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "round2_upgrade.team.priority",
                    "--data",
                    str(root),
                    "--exports",
                    str(root),
                    "--reference",
                    str(root / "ref.csv"),
                    "--out",
                    str(out),
                ],
                check=True,
                capture_output=True,
            )
            result = json.loads((out / "summary.json").read_text())
            self.assertEqual(result["R18_percent"], 60)
            self.assertEqual(result["reference_disagreements_60_40"], 0)
            self.assertTrue(pd.read_csv(out / "scores.csv").ba.eq(1).all())


if __name__ == "__main__":
    unittest.main()
