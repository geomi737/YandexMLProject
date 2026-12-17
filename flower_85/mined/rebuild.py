"""Reproduce the reviewed training set from local source photos without PyTorch."""

import argparse
import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
DATA = Path("flower-atlas-train")


def index(path, key="Id"):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate key in {path}")
    return result


def verified(supplement=False):
    if supplement:
        candidates = review = index(HERE / "supplement.csv")
        if set(candidates) & set(index(HERE / "selected.csv")):
            raise ValueError("Duplicate candidate in supplement")
    else:
        candidates = index(HERE / "selected.csv")
        review = index(HERE / "review.csv")
    if set(candidates) != set(review):
        raise ValueError("Review does not cover all training windows")
    labels = index(DATA / "train.csv")
    attrs = index(DATA / "train_attributes.csv")
    parents = index(DATA / "train_crop_bouquets.csv")
    catalog = index(DATA / "train_bouquet_composition.csv", "bouquet_id")
    reserved = {parents[k]["bouquet_id"] for k, v in labels.items() if v["fold"] == "0"}
    held = {catalog[b]["image_path"] for b in reserved}
    groups = defaultdict(list)
    for key, decision in review.items():
        row = candidates[key]
        if any(
            decision[col] != row[col]
            for col in ["template", "Target", "sha256", "dataset_tag"]
        ):
            raise ValueError("Review mismatch")
        if decision["decision"] == "skip":
            continue
        b = row["bouquet_id"]
        template = row["template"]
        ref = labels[template]
        if (
            decision["decision"] != "keep"
            or not key.startswith("new_" + b + "_")
            or not key.removeprefix("new_" + b + "_").isdigit()
            or row["fold"] not in {"1", "2"}
            or b in reserved
            or row["image_path"] in held
            or catalog[b]["image_path"] != row["image_path"]
            or parents[template]["bouquet_id"] != b
            or attrs[template]["dataset_tag"] != row["dataset_tag"]
            or ref["fold"] != row["fold"]
            or ref["Target"] != row["Target"]
        ):
            raise ValueError("Unverified crop " + key)
        path = (DATA / row["image_path"]).resolve()
        if not path.is_relative_to((DATA / "bouquets/train").resolve()):
            raise ValueError("Unexpected image location")
        groups[path].append(row)
    return groups


def rebuild(out, supplement=False):
    groups = verified(supplement)
    out.mkdir(exist_ok=False, parents=True)
    images = out / "new_images"
    images.mkdir()
    exported = []
    for path, group in groups.items():
        with Image.open(path) as source:
            for row in group:
                box = tuple(int(row[k]) for k in ("left", "top", "right", "bottom"))
                if not (
                    0 <= box[0] < box[2] <= source.width
                    and 0 <= box[1] < box[3] <= source.height
                ):
                    raise ValueError("Invalid source rectangle")
                rgb = source.crop(box).convert("RGB")
                rgb.thumbnail((256, 256))
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=95)
                raw = buf.getvalue()
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("Pixel export mismatch for " + row["Id"])
                with (images / (row["Id"] + ".jpg")).open("xb") as f:
                    f.write(raw)
                exported.append(row)
    for name, cols in [
        ("new_samples", ["Id", "Target", "fold"]),
        ("sources", list(exported[0])),
    ]:
        with (out / (name + ".csv")).open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(exported)
    print(
        len(exported),
        "crops from",
        len(groups),
        "different photos and",
        len({r["Target"] for r in exported}),
        "classes",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--supplement", action="store_true", help="Only the later, untrained set"
    )
    args = p.parse_args()
    rebuild(args.out, args.supplement)
