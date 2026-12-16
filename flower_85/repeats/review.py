"""Prepare training-only pairs for visual verification before assigning any labels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..audit.run import DATA
from .extract import BOX, ROOT, sources
from .search import iou
from .select import save_crops


def extra_candidates(scored, strict):
    remaining = scored[
        scored.separate
        & ~scored.passes
        & (scored.score >= 0.70)
        & (scored.competitor <= 0.3)
    ]
    remaining = remaining.sort_values("score", ascending=False).drop_duplicates(
        ["bouquet_id", "suggestion"]
    )
    keep = []
    for parent, part in remaining.groupby("bouquet_id", sort=True):
        used = strict[strict.bouquet_id == parent]
        part = part[~part.suggestion.isin(used.suggestion)]
        if len(used) and len(part):
            part = part[iou(part[BOX].to_numpy(), used[BOX].to_numpy()).max(1) <= 0.25]
        keep.append(part)
    return pd.concat(keep).assign(passes=True)


def verify(frame, root):
    tr = sources().query("Target>=0").set_index("Id")
    if not frame.Id.is_unique or not frame.sha256.is_unique:
        raise ValueError("Duplicate crop")
    original = tr.loc[frame.template]
    for k in ("fold", "bouquet_id", "image_path"):
        np.testing.assert_array_equal(frame[k], original[k])
    np.testing.assert_array_equal(frame.suggestion, original.Target)
    for parent, part in frame.groupby("bouquet_id"):
        a = part[BOX].to_numpy()
        b = tr[tr.bouquet_id == parent][BOX].to_numpy()
        if (iou(a, b) > 0).any() or np.triu(iou(a, a), 1).max() > 0.25:
            raise ValueError("Crop overlaps a template or another proposal")
    for item in frame.itertuples():
        file = root / item.file
        if hashlib.sha256(file.read_bytes()).hexdigest() != item.sha256:
            raise ValueError("Different image")


def plot(frame, root, start):
    from matplotlib.figure import Figure

    names = pd.read_csv(DATA / "classes.csv").set_index("Target").label_id
    fig = Figure(figsize=(15, 13), dpi=90)
    axes = fig.subplots(8, 10)
    for ax in axes.flat:
        ax.set_axis_off()
    for n, item in frame.iloc[start : start + 40].iterrows():
        for j, file in enumerate(
            [DATA / "train" / (item.template + ".jpg"), root / item.file]
        ):
            ax = axes[(n - start) // 5, (n % 5) * 2 + j]
            with Image.open(file) as im:
                ax.imshow(im)
            ax.set_title(
                f"{n} {names.loc[item.suggestion]}" if j == 0 else f"{n} candidate",
                fontsize=8,
            )
    fig.subplots_adjust(
        left=0.01, bottom=0.01, right=0.99, top=0.97, hspace=0.32, wspace=0.04
    )
    with (root / f"pairs_{start:03d}.jpg").open("xb") as f:
        fig.savefig(f, format="jpg", pil_kwargs={"quality": 93})
    fig.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection", type=Path, default=ROOT / "f85_repeat_selection_v2"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    scored = pd.read_csv(args.selection / "scored.csv")
    strict = pd.read_csv(args.selection / "shortlist.csv")
    args.out.mkdir(exist_ok=False, parents=True)
    extra = save_crops(args.out, extra_candidates(scored, strict))
    for row in strict.itertuples():
        source = args.selection / "new_images" / (row.Id + ".jpg")
        with (args.out / "new_images" / source.name).open("xb") as dest:
            dest.write(source.read_bytes())
    frame = pd.concat(
        [strict, extra.sort_values(["suggestion", "Id"])], ignore_index=True
    )
    frame["file"] = "new_images/" + frame.Id + ".jpg"
    verify(frame, args.out)
    frame.to_csv(args.out / "review.csv", index=True, index_label="row", mode="x")
    print(
        len(frame), frame.bouquet_id.nunique(), frame.suggestion.nunique(), flush=True
    )
    if args.plot:
        for n in range(0, len(frame), 40):
            plot(frame, args.out, n)
            print(n, flush=True)


if __name__ == "__main__":
    main()
