"""Rebuild only visually retained training candidates from their parent photographs."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..audit.run import DATA, split
from .extract import BOX
from .search import iou

HERE = Path(__file__).parent
MANIFEST = HERE / "retained.csv"
KEYS = ["Id", "Target", "template", "bouquet_id", "image_path", "fold", *BOX, "sha256"]


def decisions():
    files = sorted((HERE / "labels").glob("part_*.csv"))
    table = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
    if not table.Id.is_unique or not table.decision.isin(["keep", "skip"]).all():
        raise ValueError("Missing or repeated decision")
    np.testing.assert_array_equal(table.row, np.arange(628))
    return table


def build(review):
    labels = decisions()
    frame = pd.read_csv(review / "review.csv")
    pd.testing.assert_frame_equal(frame[["row", "Id"]], labels[["row", "Id"]])
    return (
        frame[labels.decision == "keep"]
        .rename(columns={"suggestion": "Target"})[KEYS]
        .reset_index(drop=True)
    )


def validate(frame):
    retained = decisions().query("decision=='keep'")
    np.testing.assert_array_equal(frame.Id, retained.Id)
    ids, _, _ = split()
    tr = pd.read_csv(DATA / "train.csv").set_index("Id").loc[ids].reset_index()
    tr = tr.merge(
        pd.read_csv(DATA / "train_crop_bouquets.csv"), on="Id", validate="1:1"
    )
    attrs = pd.read_csv(
        DATA / "train_bouquet_composition.csv",
        usecols=["bouquet_id", "image_path", "width", "height"],
    )
    tr = tr.merge(attrs, on="bouquet_id", validate="m:1")
    ref = tr.set_index("Id", verify_integrity=True).loc[frame.template]
    for k in ("Target", "bouquet_id", "image_path", "fold"):
        np.testing.assert_array_equal(frame[k], ref[k])
    if (
        not frame.sha256.is_unique
        or not frame.Id.str.fullmatch("repeat_(?:b30|img)_[0-9a-f]{20}_[0-9]+").all()
        or not all(
            i.startswith("repeat_" + name + "_")
            for i, name in zip(frame.Id, frame.template, strict=True)
        )
        or (frame.left < 0).any()
        or (frame.top < 0).any()
        or (frame.right > ref.width.to_numpy()).any()
        or (frame.bottom > ref.height.to_numpy()).any()
        or (frame.left >= frame.right).any()
        or (frame.top >= frame.bottom).any()
    ):
        raise ValueError("Duplicate or invalid crop")
    for parent, part in frame.groupby("bouquet_id"):
        a = part[BOX].to_numpy()
        b = tr[tr.bouquet_id == parent][["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        if (iou(a, b) > 0).any() or np.triu(iou(a, a), 1).max() > 0.25:
            raise ValueError("Overlapping crops")


def restore(frame, out):
    validate(frame)
    out.mkdir(exist_ok=False, parents=True)
    (out / "new_images").mkdir()
    for path, group in frame.groupby("image_path"):
        with Image.open(DATA / path) as source:
            for row in group.itertuples():
                image = source.crop((row.left, row.top, row.right, row.bottom)).convert(
                    "RGB"
                )
                image.thumbnail((256, 256))
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=95)
                data = buf.getvalue()
                if hashlib.sha256(data).hexdigest() != row.sha256:
                    raise ValueError(f"Different pixels for {row.Id}")
                with (out / "new_images" / (row.Id + ".jpg")).open("xb") as file:
                    file.write(data)
    frame.to_csv(out / "retained.csv", mode="x", index=False)
    print(
        "Crops",
        len(frame),
        "bouquets",
        frame.bouquet_id.nunique(),
        "species",
        frame.Target.nunique(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review",
        type=Path,
        help="Verify against a regenerated contact sheet manifest",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(MANIFEST)
    if args.review:
        pd.testing.assert_frame_equal(frame, build(args.review))
    restore(frame, args.out)


if __name__ == "__main__":
    main()
