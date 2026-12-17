"""Describe coverage after review. Validation labels are used for reporting only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..audit.run import DATA, split
from .rebuild import HERE


def coverage(auto, clean):
    _, va, _ = split()
    before = pd.read_csv(auto / "validation.csv")
    after = pd.read_csv(clean / "validation.csv")
    anchor = pd.read_csv(clean / "transfer" / "validation.csv")
    for frame in (before, after, anchor):
        pd.testing.assert_frame_equal(frame[va.columns], va)
    np.testing.assert_array_equal(before.template, after.template)
    np.testing.assert_array_equal(before.original, after.original)
    rows = va.assign(
        reference=anchor.reference,
        template=before.template,
        automatic=before.mined,
        reviewed=after.mined,
    )
    classes = pd.read_csv(DATA / "classes.csv").set_index("Target")
    decisions = pd.read_csv(HERE / "review.csv")
    result = []
    for tag, group in rows.groupby("dataset_tag"):
        counts = decisions[decisions.dataset_tag == tag]
        kept = counts[counts.decision == "keep"]
        for cls, part in group.groupby("Target"):
            result.append(
                {
                    "dataset_tag": tag,
                    "Target": cls,
                    "label": classes.loc[cls, "label_ru"],
                    "automatic_crops": int((counts.Target == cls).sum()),
                    "kept": int((kept.Target == cls).sum()),
                    "n": len(part),
                    **{
                        k: int((part[k] == cls).sum())
                        for k in ["reference", "template", "automatic", "reviewed"]
                    },
                }
            )
    return pd.DataFrame(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--automatic", type=Path, required=True)
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = coverage(args.automatic, args.clean)
    data.to_csv(args.out, mode="x", index=False)
    for (tag, covered), group in data.groupby(["dataset_tag", data.kept > 0]):
        print(
            tag,
            "covered" if covered else "absent",
            len(group),
            "classes",
            group.n.sum(),
            "crops",
        )
        for name in ["reference", "template", "automatic", "reviewed"]:
            print(
                name,
                round(100 * (group[name] / group.n).mean(), 3),
                "errors",
                (group.n - group[name]).sum(),
            )
