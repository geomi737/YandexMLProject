"""Mine non-annotated instances using two final-step teachers and a central patch vote."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.special import softmax

from flower_rethink.train import DATA, ROOT, frames
from sampling_factory.multitask_support import PADDING

from ..regions import EPOCHS, STEPS, RegionNet

IMAGES = ROOT / "sweep_v2/pseudo_images"
BOX = ["left", "top", "right", "bottom"]
GT = ["x_min", "y_min", "x_max", "y_max"]


def sources(tr):
    rows = pd.read_csv(ROOT / "rethink_harvest/rebuilt_from_bouquets.csv")
    candidates = pd.read_csv(ROOT / "sweep_v2/candidates.csv")
    pd.testing.assert_frame_equal(
        rows[candidates.columns],
        candidates.query("source=='fresh'").reset_index(drop=True),
    )
    parents = tr[["bouquet_id", "fold", "image_path", "dataset_tag"]].drop_duplicates()
    parents = parents.set_index("bouquet_id", verify_integrity=True)
    if set(parents.index) != set(rows.bouquet_id) or not rows.Id.is_unique:
        raise ValueError("Unexpected parent or duplicate ID")
    for k in ["fold", "image_path"]:
        np.testing.assert_array_equal(rows[k], parents.loc[rows.bouquet_id, k])
    if (
        not rows.fold.isin([1, 2]).all()
        or not rows.Id.str.fullmatch("new_bqt_[0-9a-f]+_[0-9]+").all()
    ):
        raise ValueError("Invalid training window")
    rows["dataset_tag"] = rows.bouquet_id.map(parents.dataset_tag)
    return rows.drop_duplicates("sha256").reset_index(drop=True)


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def teacher(tr, name):
    folder = ROOT / f"f85_{name}_s81"
    path = folder / "epoch_800.pt"
    cols = ["Id", "Target", "bouquet_id", "image_path", "fold"]
    pd.testing.assert_frame_equal(pd.read_csv(folder / "sources.csv"), tr[cols])
    sha = digest(path)
    with np.load(ROOT / "f85_pair_scores/logits.npz") as pack:
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        np.testing.assert_array_equal(pack[name + "_sha256"], sha)
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    cfg = state["config"]
    if (
        cfg["variant"],
        cfg["seed"],
        cfg["fold"],
        cfg["smoke"],
        state["epoch"],
        state["sched"]["last_epoch"],
    ) != (name, 81, 0, False, EPOCHS, EPOCHS * STEPS):
        raise ValueError("Unexpected teacher")
    model = RegionNet()
    model.load_state_dict(state["model"])
    return model.eval().to("cuda", memory_format=torch.channels_last), sha


def pixels(rows):
    out = np.empty((len(rows), 112, 112, 4), dtype=np.uint8)
    for i, row in enumerate(rows.itertuples()):
        extra = hasattr(row, "sha256")
        path = (IMAGES if extra else DATA / "train") / (row.Id + ".jpg")
        raw = path.read_bytes()
        if extra and hashlib.sha256(raw).hexdigest() != row.sha256:
            raise ValueError("Wrong JPEG: " + row.Id)
        with Image.open(io.BytesIO(raw)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB").convert("RGBA")
            out[i] = ImageOps.pad(
                rgb, (112, 112), Image.Resampling.BILINEAR, color=(*PADDING, 0)
            )
    return torch.from_numpy(out).permute(0, 3, 1, 2).cuda()


@torch.inference_mode()
def infer(tr, rows):
    a, left = teacher(tr, "global")
    b, right = teacher(tr, "region")
    batches = []
    for start in range(0, len(rows), 48):
        x = pixels(rows.iloc[start : start + 48])[:, :3].float() / 127.5 - 1
        x = torch.cat((x, x.flip(3))).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.bfloat16):
            z = a(x)
            y, patch = b(x, regions=True)
        center = patch[:, :, 4:10, 4:10].mean((2, 3))
        batches.append(
            torch.stack([*z.chunk(2), *y.chunk(2), *center.chunk(2)], 1).cpu().numpy()
        )
        if start % 1440 == 0:
            print("Scored", start + len(x) // 2, "of", len(rows), flush=True)
    return np.concatenate(batches), [left, right]


def overlaps(box, others):
    lo = np.maximum(others[:, :2], box[:2])
    hi = np.minimum(others[:, 2:], box[2:])
    cut = np.maximum(0, hi - lo).prod(1)
    area = (others[:, 2:] - others[:, :2]).prod(1)
    return cut / ((box[2:] - box[:2]).prod() + area - cut)


def select(tr, rows, z):
    if z.shape != (len(rows), 6, 30) or not np.isfinite(z).all():
        raise ValueError("Invalid teacher logits")
    probs = softmax(z[:, :4].astype(float), axis=2).mean(1)
    top = probs.argmax(1)
    center = z[:, 4:].mean(1).argmax(1)
    agree = (z[:, :4].argmax(2) == top[:, None]).all(1) & (center == top)
    proposals = rows.assign(Target=top, confidence=probs.max(1))
    proposals = proposals[agree & (proposals.confidence >= 0.55)]
    proposals = proposals.sort_values("confidence", ascending=False, kind="stable")
    by_bouquet = dict(tuple(tr.groupby("bouquet_id")))
    keep = []
    for bouquet, part in proposals.groupby("bouquet_id"):
        gt = by_bouquet[bouquet]
        boxes = gt[GT].to_numpy()
        used = []
        for i, row in part.iterrows():
            matches = gt[gt.Target == row.Target]
            if matches.empty or used.count(row.Target) >= 3:
                continue
            box = row[BOX].to_numpy(dtype=int)
            mid = (box[:2] + box[2:]) / 2
            if (
                overlaps(box, boxes).max() > 0.2
                or ((boxes[:, :2] <= mid).all(1) & (mid < boxes[:, 2:]).all(1)).any()
            ):
                continue
            keep.append((i, matches.Id.iloc[used.count(row.Target) % len(matches)]))
            used.append(row.Target)
            boxes = np.vstack((boxes, box))
    return rows_with_templates(proposals, keep)


def rows_with_templates(proposals, keep):
    selected = proposals.loc[[k for k, _ in keep]].copy()
    selected["template"] = [s for _, s in keep]
    return selected.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    tr, _, _ = frames(0)
    rows = sources(tr)
    if args.smoke:
        rows = rows.iloc[:96]
    print("Windows", len(rows), "parents", rows.bouquet_id.nunique(), flush=True)
    z, teachers = infer(tr, rows)
    extra = select(tr, rows, z)
    print(
        extra.groupby("dataset_tag").agg(
            {"Id": "size", "Target": "nunique", "bouquet_id": "nunique"}
        ),
        flush=True,
    )
    args.out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(
        args.out / "votes.npz",
        ids=rows.Id.to_numpy(str),
        train_ids=tr.Id.to_numpy(str),
        z=z,
        teachers=teachers,
    )
    extra.to_csv(args.out / "selected.csv", mode="x", index=False)
    (args.out / "source.json").write_text(
        json.dumps({"teachers": teachers, "windows": len(rows), "smoke": args.smoke})
    )


if __name__ == "__main__":
    main()
