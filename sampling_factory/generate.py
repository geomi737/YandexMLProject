import argparse
import csv
import random
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from ansamble_experiment.experiment import IMAGE_SIZE, PADDING, PROJECT_ROOT
from ansamble_experiment.overfix_experiment import OUTPUT_DIR as TEACHER_DIR
from ansamble_experiment.overfix_experiment import load_ensemble, write_json

FACTORY_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "flower-atlas-train"
FIELDS = ("Id", "Target", "fold")
SEED = 42
BATCH_SIZE = 96


def load_bouquets(data_dir, *, mono_only=False):
    train = pd.read_csv(data_dir / "train.csv")
    membership = pd.read_csv(data_dir / "train_bouquet_membership_onehot.csv")
    boxes = pd.read_csv(data_dir / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"])
    classes = pd.read_csv(data_dir / "classes.csv").sort_values("Target")
    has_columns = [f"has_{name}" for name in classes.label_id]
    bouquet_columns = [name for name in membership.columns if name.startswith("bqt_")]
    onehot = membership[bouquet_columns]
    if not onehot.isin([0, 1]).all().all() or not onehot.sum(axis=1).eq(1).all():
        raise ValueError("Membership must identify one source bouquet per crop")
    membership = membership[["Id", *has_columns]].assign(bouquet_id=onehot.idxmax(axis=1))
    examples = train.merge(membership, on="Id", validate="one_to_one")
    aligned_boxes = boxes.set_index("Id").loc[examples.Id, "bouquet_id"].tolist()
    if len(examples) != len(train) or examples.bouquet_id.tolist() != aligned_boxes:
        raise ValueError("Source bouquet IDs disagree across training metadata")
    if not examples[has_columns].isin([0, 1]).all().all():
        raise ValueError("Expected binary class-membership indicators")

    manifests = pd.read_csv(data_dir / "train_bouquet_composition.csv").set_index("bouquet_id")
    heldout = set(examples.loc[examples.fold.eq(0), "bouquet_id"])
    if mono_only:
        attributes = pd.read_csv(data_dir / "train_attributes.csv", usecols=["Id", "arrangement_type"])
        examples = examples.merge(attributes, on="Id", validate="one_to_one")
        if len(examples) != len(train) or not examples.arrangement_type.isin(["mono", "mixed"]).all():
            raise ValueError("Expected mono or mixed arrangement attributes for every crop")
        if examples.groupby("bouquet_id").arrangement_type.nunique().gt(1).any():
            raise ValueError("Inconsistent arrangement type within a source bouquet")
        examples = examples[examples.arrangement_type.eq("mono")]
    bouquets = {}
    for bouquet_id, group in examples.groupby("bouquet_id", sort=True):
        if bouquet_id in heldout:
            continue
        presence = group[has_columns].drop_duplicates()
        if len(presence) != 1 or not presence.iloc[0].any():
            raise ValueError(f"Inconsistent class membership for {bouquet_id}")
        allowed = set(classes.loc[presence.iloc[0].to_numpy(dtype=bool), "Target"])
        image_path = data_dir / manifests.at[bouquet_id, "image_path"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        bouquets[bouquet_id] = (image_path, allowed)
    return bouquets, heldout, len(classes)


def random_crop_box(image_size, rng):
    width, height = image_size
    size = rng.uniform(0.07, 0.32) * min(width, height)
    aspect = rng.uniform(0.8, 1.25)
    crop_width = max(1, round(size * aspect))
    crop_height = max(1, round(size / aspect))
    left = rng.randrange(width - crop_width + 1)
    top = rng.randrange(height - crop_height + 1)
    return left, top, left + crop_width, top + crop_height


def random_crop(image, rng, *, image_size=IMAGE_SIZE):
    crop = image.crop(random_crop_box(image.size, rng))
    return ImageOps.pad(
        crop, (image_size, image_size), method=Image.Resampling.BILINEAR, color=PADDING,
    )


def source_and_attempt(image_id):
    bouquet, seed, attempt = image_id.removeprefix("sf_").rsplit("_", 2)
    return bouquet, int(seed), int(attempt)


def replay_crops(data_dir, reference_dir, image_dir, rows, *, image_size):
    filenames = {f"{image_id}.jpg" for image_id in rows.Id}
    if image_dir.is_dir():
        if {path.name for path in image_dir.iterdir()} != filenames:
            raise ValueError(f"Replayed crop IDs differ in {image_dir}")
        for filename in filenames:
            with Image.open(image_dir / filename) as image:
                if image.size != (image_size, image_size):
                    raise ValueError(f"Unexpected crop size: {image_dir / filename}")
        return

    bouquets, _, _ = load_bouquets(data_dir)
    by_bouquet = {}
    for image_id in rows.Id:
        bouquet, seed, attempt = source_and_attempt(image_id)
        by_bouquet.setdefault(bouquet, []).append((image_id, f"{seed}:{bouquet}:{attempt}"))

    with TemporaryDirectory(dir=image_dir.parent) as temp:
        staging = Path(temp) / image_dir.name
        staging.mkdir()
        for bouquet, crops in by_bouquet.items():
            with Image.open(bouquets[bouquet][0]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            for image_id, key in crops:
                filename = f"{image_id}.jpg"
                buffer = BytesIO()
                random_crop(image, random.Random(key)).save(buffer, format="JPEG", quality=95, subsampling=0)
                if buffer.getvalue() != (reference_dir / "new_images" / filename).read_bytes():
                    raise ValueError(f"Crop replay does not match the stored original: {image_id}")
                crop = random_crop(image, random.Random(key), image_size=image_size)
                crop.save(staging / filename, quality=95, subsampling=0)
        staging.replace(image_dir)
    print(f"Replayed {len(filenames)} verified pseudo-labeled crops from source bouquets at {image_size}px", flush=True)


@torch.inference_mode()
def predict_crops(teacher, crops, device):
    pixels = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
    pixels = pixels.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        return teacher(pixels).argmax(dim=1).tolist()


def generate(data_dir, output_dir, *, count=100, max_rounds=10, seed=SEED,
             mono_only=False, device=None):
    if count < 1 or max_rounds < 1:
        raise ValueError("count and max_rounds must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "new_images"
    csv_path = output_dir / "new_samples.csv"
    summary_path = output_dir / "generation.json"
    for path in (image_dir, csv_path, summary_path):
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose a new output directory.")
    bouquets, heldout, num_classes = load_bouquets(data_dir, mono_only=mono_only)
    if not bouquets:
        raise ValueError("No training bouquets match the source filter")
    teacher, checkpoints = load_ensemble(TEACHER_DIR / "checkpoints", num_classes=num_classes)
    teacher.to(device=device, memory_format=torch.channels_last)
    print(f"{device} · {len(bouquets)} source bouquets · {len(heldout)} held out · "
          f"target {count} in total", flush=True)

    accepted = []
    attempted = 0
    sources = list(bouquets)
    for attempt in range(max_rounds):
        for start in range(0, len(sources), BATCH_SIZE):
            batch = sources[start:start + BATCH_SIZE]
            crops = []
            for bouquet in batch:
                path, _ = bouquets[bouquet]
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                crops.append(random_crop(image, random.Random(f"{seed}:{bouquet}:{attempt}")))
            targets = predict_crops(teacher, crops, device)
            attempted += len(batch)
            for bouquet, crop, target in zip(batch, crops, targets):
                if target in bouquets[bouquet][1]:
                    image_id = f"sf_{bouquet}_{seed}_{attempt:05d}"
                    accepted.append((image_id, crop, target))
        print(f"Round {attempt + 1}: {len(accepted)} candidates passed from {attempted}", flush=True)
        if len(accepted) >= count:
            break
    if len(accepted) < count:
        raise RuntimeError(f"Only {len(accepted)} of {count} crops passed; increase --max-rounds")

    chosen = random.Random(seed).sample(accepted, count)
    with TemporaryDirectory(dir=output_dir) as temporary:
        temporary = Path(temporary)
        staging_images = temporary / image_dir.name
        staging_images.mkdir()
        staging_csv = temporary / csv_path.name
        with staging_csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for image_id, crop, target in chosen:
                crop.save(staging_images / f"{image_id}.jpg", quality=95, subsampling=0)
                writer.writerow({"Id": image_id, "Target": target, "fold": 3})
        staging_images.replace(image_dir)
        staging_csv.replace(csv_path)

    summary = {
        "target_crops": count,
        "seed": seed,
        "training_bouquets": len(bouquets),
        "heldout_bouquets": len(heldout),
        "mono_only": mono_only,
        "classified_candidates": attempted,
        "candidates_passing_membership": len(accepted),
        "accepted_crops": len(chosen),
        "selected_bouquets": len({source_and_attempt(image_id)[0] for image_id, _, _ in chosen}),
        "teacher_checkpoint_epochs": [checkpoint["epoch"] for checkpoint in checkpoints],
    }
    write_json(summary_path, summary)
    print(f"Saved {summary['accepted_crops']} crops from {summary['selected_bouquets']} bouquets", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate pseudo-labeled crops from training bouquets.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=FACTORY_DIR)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--mono-only", action="store_true", help="Use train_attributes.csv to select mono bouquets")
    args = parser.parse_args()
    generate(args.data_dir, args.output_dir, count=args.count,
             max_rounds=args.max_rounds, seed=args.seed, mono_only=args.mono_only)
