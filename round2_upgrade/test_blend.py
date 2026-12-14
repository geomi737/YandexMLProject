"""Synthetic fixtures only. No competition predictions or metrics are used."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from round2_upgrade import blend


class SyntheticWeightTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tr = pd.DataFrame(
            {
                "Id": list("abcdef"),
                "Target": [0, 0, 1, 1, 0, 1],
                "fold": [0, 0, 1, 1, 2, 2],
            }
        )
        self.tr.to_csv(self.root / "train.csv", index=False)
        self.groups = pd.DataFrame({"Id": list("abcdef"), "bouquet_id": list("xxyyzz")})
        self.groups.to_csv(self.root / "train_crop_bouquets.csv", index=False)
        (self.root / "kaggle_test").mkdir()
        pd.DataFrame({"Id": ["j", "k"]}).to_csv(
            self.root / "kaggle_test/sample_submission.csv", index=False
        )
        self.a = np.eye(30)[[1, 1, 1, 1, 0, 1]]
        self.b = np.eye(30)[[0, 0, 0, 0, 1, 0]]

    def test_synthetic_holdout_and_pooled_recall(self):
        scores, grid, details, best = blend.experiment(self.tr, self.a, self.b)
        self.assertEqual(best, 60)
        self.assertEqual(details.crossfit_a_pct.tolist(), [60] * 6)
        self.assertEqual(grid.selected.sum(), 4)
        self.assertAlmostEqual(
            scores.loc[
                scores.method.eq("crossfit") & scores.fold.eq("pooled"), "ba"
            ].item(),
            2 / 3,
        )
        changed = self.tr.copy()
        changed.loc[changed.fold == 0, "Target"] = 1
        self.assertEqual(
            blend.experiment(changed, self.a, self.b)[2].crossfit_a_pct.iloc[0], 60
        )
        # Flip contradictory held labels when training folds prefer B.
        self.assertEqual(
            blend.experiment(self.tr, self.b, self.a)[2].crossfit_a_pct.iloc[0], 45
        )
        self.assertEqual(
            blend.experiment(changed, self.b, self.a)[2].crossfit_a_pct.iloc[0], 45
        )
        self.assertAlmostEqual(
            blend.ba(np.array([1, 1, 1, 2]), np.array([1, 1, 1, 1])), 0.5
        )

    def test_synthetic_all_oof_selection_must_not_score_itself(self):
        labels = self.tr.assign(Target=[0, 0, 1, 1, 1, 1])
        a = np.eye(30)[[0] * 6]
        b = np.eye(30)[[1] * 6]
        scores, _, details, final = blend.experiment(labels, a, b)
        # A and B tie on both classes. Holding fold 0 leaves only class 1.
        self.assertEqual(final, 60)
        self.assertEqual(details.crossfit_a_pct.tolist(), [45, 45, 60, 60, 60, 60])
        pooled = scores[scores.fold.eq("pooled")].set_index("method")
        self.assertEqual(pooled.loc["crossfit", "ba"], 0.0)
        self.assertEqual(pooled.loc["crossfit", "lost"], 2)
        self.assertEqual(pooled.loc["fixed60", "ba"], 0.5)

    def test_synthetic_invalid_ids_classes_folds_and_scores(self):
        raw = {"ids": np.array(self.tr.Id, dtype=str), "probs": self.a}
        self.assertTrue(np.array_equal(blend.aligned(raw, self.tr), self.a))
        for bad in (
            {"ids": np.array(list("abcdex"))},
            {"ids": np.array(list("abcdee"))},
            {"probs": self.a[:, :29]},
            {"probs": self.a.astype(int)},
            {"probs": self.a * 0.9},
            {"probs": self.a * np.nan},
            {"fold": np.array([0] * 6)},
            {"fold": np.array([0])},
        ):
            with self.assertRaises(ValueError):
                blend.aligned({**raw, **bad}, self.tr)
        self.groups.loc[0, "bouquet_id"] = "z"
        self.groups.to_csv(self.root / "train_crop_bouquets.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Shared bouquet"):
            blend.read_data(self.root)

    def test_synthetic_cli_aligns_rows_and_refuses_overwrite(self):
        ids = self.tr.Id.to_numpy(dtype=str)
        for tag, values, order in (
            ("A", self.b, slice(None, None, -1)),
            ("B", self.a, slice(None)),
        ):
            np.savez(
                self.root / f"{tag}.npz",
                ids=ids[order],
                probs=values[order],
                fold=self.tr.fold.to_numpy()[order],
                test_ids=np.array(["k", "j"]),
                test_probs=np.eye(30)[[7, 4]],
            )
        out = self.root / "synthetic"
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "round2_upgrade.blend",
            str(self.root / "A.npz"),
            str(self.root / "B.npz"),
            "--data",
            str(self.root),
            "--out",
            str(out),
            "--names",
            "Synthetic_A",
            "Synthetic_B",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["test_a_pct"], 45)
        test = pd.read_csv(out / summary["submission"])
        self.assertEqual(test.to_dict("list"), {"Id": ["j", "k"], "Target": [4, 7]})
        repeat = subprocess.run(cmd, check=False, capture_output=True)
        self.assertNotEqual(repeat.returncode, 0)
        self.assertIn(b"FileExistsError", repeat.stderr)


if __name__ == "__main__":
    unittest.main()
