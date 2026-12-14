"""Generate ground-truth bbox-jittered crops directly from full bouquet photos (zero model noise, zero fold leakage)."""

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ansamble_experiment.experiment import PADDING

ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    Path.home() / ".cache/kagglehub/competitions/bouquet-flowers-yndxlcm"
    / "bouquet30_kaggle_participants"
)


def jitter_box(
    x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int,
    rng: random.Random, mode: str,
) -> tuple[int, int, int, int]:
    bw = max(8, x2 - x1)
    bh = max(8, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    if mode == "wider":
        scale = rng.uniform(1.12, 1.26)
        dx = rng.uniform(-0.08, 0.08) * bw
        dy = rng.uniform(-0.08, 0.08) * bh
    elif mode == "tighter":
        scale = rng.uniform(0.84, 0.94)
        dx = rng.uniform(-0.08, 0.08) * bw
        dy = rng.uniform(-0.08, 0.08) * bh
    else:  # shift (±10px or ±10% of box)
        scale = rng.uniform(0.95, 1.12)
        shift_x = max(10.0, 0.10 * bw)
        shift_y = max(10.0, 0.10 * bh)
        dx = rng.uniform(-shift_x, shift_x)
        dy = rng.uniform(-shift_y, shift_y)

    nw = max(8.0, bw * scale)
    nh = max(8.0, bh * scale)
    nx1 = int(round(max(0.0, min(img_w - 8.0, cx + dx - 0.5 * nw))))
    ny1 = int(round(max(0.0, min(img_h - 8.0, cy + dy - 0.5 * nh))))
    nx2 = int(round(min(float(img_w), max(nx1 + 8.0, cx + dx + 0.5 * nw))))
    ny2 = int(round(min(float(img_h), max(ny1 + 8.0, cy + dy + 0.5 * nh))))
    return nx1, ny1, nx2, ny2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--target-count", type=int, default=3000, help="Approximate number of extra jittered crops")
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "self_training" / "bbox_jitter_fold0")
    args = parser.parse_args()

    tr = pd.read_csv(args.data_dir / "train.csv")
    at = pd.read_csv(args.data_dir / "train_attributes.csv")
    cb = pd.read_csv(args.data_dir / "train_crop_bouquets.csv")
    bc = pd.read_csv(args.data_dir / "train_bouquet_composition.csv")[["bouquet_id", "image_path"]]

    df = (
        tr[tr.fold != args.val_fold]
        .merge(at, on="Id", validate="one_to_one")
        .merge(cb, on="Id", validate="one_to_one")
        .merge(bc, on="bouquet_id", validate="many_to_one")
        .reset_index(drop=True)
    )

    # Allocate jitter copies per crop: give slightly more copies to rarer classes
    cls_counts = df["Target"].value_counts().to_dict()
    median_cnt = sorted(cls_counts.values())[len(cls_counts) // 2]
    rng = random.Random(args.seed)

    # Assign 1..3 copies per crop so total is close to target_count
    copies_per_row = []
    for _, row in df.iterrows():
        c = cls_counts[row["Target"]]
        if c < median_cnt * 0.7:
            k = 2
        elif c <= median_cnt * 1.3:
            k = 1 if rng.random() < 0.5 else 2
        else:
            k = 1
        copies_per_row.append(k)
    df["num_copies"] = copies_per_row

    # Adjust total to match target_count closely
    total = int(df["num_copies"].sum())
    idxs = list(range(len(df)))
    rng.shuffle(idxs)
    for i in idxs:
        if total >= args.target_count:
            break
        df.at[i, "num_copies"] += 1
        total += 1

    img_dir = args.output_dir / "new_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    modes = ("wider", "shift", "tighter")
    rows = []
    for bouquet_id, group in df.groupby("bouquet_id", sort=True):
        img_path = args.data_dir / group["image_path"].iloc[0]
        with Image.open(img_path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        img_w, img_h = image.size
        for _, row in group.iterrows():
            k = int(row["num_copies"])
            row_rng = random.Random(f"{args.seed}:{row['Id']}")
            for j in range(k):
                mode = modes[j % len(modes)]
                box = jitter_box(
                    int(row["x_min"]), int(row["y_min"]), int(row["x_max"]), int(row["y_max"]),
                    img_w, img_h, row_rng, mode,
                )
                crop = ImageOps.pad(
                    image.crop(box), (args.image_size, args.image_size),
                    method=Image.Resampling.BILINEAR, color=PADDING,
                )
                new_id = f"bj_f{args.val_fold}_{row['Id']}_{j}_{mode[0]}"
                crop.save(img_dir / f"{new_id}.jpg", quality=95, subsampling=0)
                rows.append({
                    "Id": new_id,
                    "Target": int(row["Target"]),
                    "fold": int(row["fold"]),
                    "object_type": row["object_type"],
                    "arrangement_type": row["arrangement_type"],
                    "difficulty": row["difficulty"],
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.output_dir / "new_samples.csv", index=False)
    meta = {
        "val_fold": args.val_fold,
        "base_crops": len(df),
        "generated_crops": len(out_df),
        "image_size": args.image_size,
        "seed": args.seed,
        "min_cls": int(out_df["Target"].value_counts().min()),
        "max_cls": int(out_df["Target"].value_counts().max()),
    }
    (args.output_dir / "generation.json").write_text(json.dumps(meta, indent=2))
    print(f"Generated {len(out_df)} ground-truth bbox-jitter crops (min_cls={meta['min_cls']}, max_cls={meta['max_cls']}) -> {args.output_dir}")


if __name__ == "__main__":
    main()
