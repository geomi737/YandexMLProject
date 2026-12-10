import argparse
import hashlib
import json
import random
from collections import defaultdict
from io import BytesIO
from itertools import count
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from ansamble_experiment.experiment import BEST_METRIC, IMAGE_SIZE
from ansamble_experiment.overfix_experiment import load_ensemble, write_json
from sampling_factory.confident import (
    CONFIDENCE, MAX_PER_BOUQUET, MIN_VOTES, OUTPUT_DIR as FIRST_ROUND,
    SEEDS, prediction_votes, run as train,
)
from sampling_factory.generate import (
    BATCH_SIZE, DATA_DIR, FACTORY_DIR, FIELDS, SEED, load_bouquets, random_crop, source_and_attempt,
)
from sampling_factory.train import load_generated

OUTPUT_DIR = FACTORY_DIR / "self_training"


def arrangement_types(data_dir):
    boxes = pd.read_csv(data_dir / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"])
    attributes = pd.read_csv(data_dir / "train_attributes.csv", usecols=["Id", "arrangement_type"])
    rows = boxes.merge(attributes, on="Id", validate="one_to_one")
    if len(rows) != len(boxes) or not rows.arrangement_type.isin(["mono", "mixed"]).all():
        raise ValueError("Expected an arrangement type for every annotated crop")
    if rows.groupby("bouquet_id").arrangement_type.nunique().gt(1).any():
        raise ValueError("Inconsistent arrangement type within a bouquet")
    return rows.drop_duplicates("bouquet_id").set_index("bouquet_id").arrangement_type


def candidate_batches(bouquets, seed, start, attempts, *, image_size=IMAGE_SIZE):
    batch = []
    for bouquet, (source, allowed) in bouquets.items():
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        for attempt in range(start, start + attempts):
            crop = random_crop(image, random.Random(f"{seed}:{bouquet}:{attempt}"), image_size=image_size)
            buffer = BytesIO()
            crop.save(buffer, format="JPEG", quality=95, subsampling=0)
            payload = buffer.getvalue()
            with Image.open(buffer) as saved:
                pixels = np.array(saved)
            image_id = f"sf_{bouquet}_{seed}_{attempt:05d}"
            batch.append((image_id, bouquet, allowed, payload, pixels))
            if len(batch) == BATCH_SIZE:
                yield batch
                batch = []
    if batch:
        yield batch


@torch.inference_mode()
def select_crops(teacher, bouquets, device, *, seed, quota, kind, excluded_jpegs, image_size=IMAGE_SIZE):
    by_source = defaultdict(list)
    seen = set(excluded_jpegs)
    attempts = 64 if kind == "mono" else 24
    for block in range(8):
        for batch in candidate_batches(bouquets, seed, block * attempts, attempts, image_size=image_size):
            pixels = torch.from_numpy(np.stack([crop[-1] for crop in batch])).permute(0, 3, 1, 2)
            pixels = pixels.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                confidence, targets, votes = prediction_votes(teacher, pixels)
            for crop, score, target, agreement in zip(batch, confidence.tolist(), targets.tolist(), votes.tolist()):
                image_id, bouquet, allowed, payload, _ = crop
                if score >= CONFIDENCE and agreement >= MIN_VOTES and target in allowed:
                    digest = hashlib.sha256(payload).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    accepted = by_source[bouquet]
                    accepted.append((score, image_id, target, payload))
                    accepted.sort(key=lambda row: (-row[0], row[1]))
                    del accepted[MAX_PER_BOUQUET:]
        available = sum(map(len, by_source.values()))
        print(f"{kind}: {available}/{quota} eligible after {(block + 1) * attempts} candidates per bouquet", flush=True)
        if available >= quota:
            break
    ranked = sorted((row for crops in by_source.values() for row in crops), key=lambda row: (-row[0], row[1]))
    return ranked[:quota]


def prepare_round(data_dir, parent, output, *, seed, device, retain_from=None, portions=1):
    if portions < 1:
        raise ValueError("portions must be positive")
    retained = Path(retain_from) if retain_from is not None else parent
    seeds = list(range(seed, seed + portions))
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "new_samples.csv"
    summary_path = output / "generation.json"
    image_dir = output / "new_images"
    if csv_path.is_file() and summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        if (summary["teacher_run"] != parent.name
                or summary.get("retained_run", parent.name) != retained.name
                or summary.get("crop_seeds", [summary["crop_seed"]]) != seeds):
            raise ValueError("Saved crop generation uses different inputs or seeds")
        return
    if any(path.exists() for path in (csv_path, summary_path, image_dir)):
        raise FileExistsError("Incomplete crop export. Use a separate output directory.")
    if retained.resolve() != parent.resolve():
        retained_summary = json.loads((retained / "generation.json").read_text())
        if retained_summary["teacher_run"] != parent.name:
            raise ValueError("The retained expansion used a different teacher")
    original = load_generated(data_dir, retained)
    excluded_jpegs = {
        hashlib.sha256((retained / "new_images" / f"{image_id}.jpg").read_bytes()).digest()
        for image_id in original.Id
    }
    first_summary = json.loads((FIRST_ROUND / "generation.json").read_text())
    quotas = first_summary["selected_by_type"]
    arrangements = arrangement_types(data_dir)
    bouquets, _, num_classes = load_bouquets(data_dir)
    teacher, checkpoints = load_ensemble(
        parent / "checkpoints" / "pseudo", num_classes=num_classes,
        stages_seeds=SEEDS, reference_checkpoint=None,
    )
    teacher.to(device=device, memory_format=torch.channels_last)

    additions = defaultdict(list)
    for kind in ("mixed", "mono"):
        sources = {key: value for key, value in bouquets.items() if arrangements.at[key] == kind}
        for crop_seed in seeds:
            selected = select_crops(
                teacher, sources, device, seed=crop_seed, quota=quotas[kind], kind=kind,
                excluded_jpegs=excluded_jpegs,
            )
            if portions > 1 and len(selected) != quotas[kind]:
                raise ValueError(f"Only {len(selected)} of {quotas[kind]} {kind} crops passed for seed {crop_seed}")
            additions[kind].extend(selected)
            excluded_jpegs.update(hashlib.sha256(payload).digest() for _, _, _, payload in selected)
        if not additions[kind]:
            raise ValueError(f"No confident new crops from {kind} bouquets")
    chosen = [row for group in additions.values() for row in group]
    new_rows = pd.DataFrame([{"Id": image_id, "Target": label, "fold": 3}
                             for _, image_id, label, _ in chosen], columns=FIELDS)
    combined = pd.concat((original, new_rows), ignore_index=True)
    if not combined.Id.is_unique:
        raise ValueError("Crop IDs overlap the previous round")

    with TemporaryDirectory(dir=output) as temporary:
        temporary = Path(temporary)
        staged_images = temporary / image_dir.name
        staged_images.mkdir()
        for image_id in original.Id:
            filename = f"{image_id}.jpg"
            copyfile(retained / "new_images" / filename, staged_images / filename)
        for _, image_id, _, payload in chosen:
            (staged_images / f"{image_id}.jpg").write_bytes(payload)
        combined.to_csv(temporary / csv_path.name, index=False)
        staged_images.replace(image_dir)
        (temporary / csv_path.name).replace(csv_path)
    write_json(summary_path, {
        "teacher_run": parent.name,
        "retained_run": retained.name,
        "teacher_checkpoint_epochs": [checkpoint["epoch"] for checkpoint in checkpoints],
        "crop_seed": seed,
        "crop_seeds": seeds,
        "min_confidence": CONFIDENCE,
        "min_votes": MIN_VOTES,
        "max_new_per_bouquet": MAX_PER_BOUQUET * portions,
        "target_by_type": {kind: quota * portions for kind, quota in quotas.items()},
        "new_by_type": {kind: len(crops) for kind, crops in additions.items()},
        "previous_crops": len(original),
        "total_crops": len(combined),
    })
    print(f"Added {len(chosen)} new crops, {len(combined)} total", flush=True)


def run(data_dir, output_dir, *, device=None):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    parent = FIRST_ROUND
    first = json.loads((parent / "results.json").read_text())
    parent_score = first["stages"][-1]["ensemble"][BEST_METRIC]
    history = [{"round": 1, "run": parent.name, "balanced_accuracy": parent_score,
                "pseudo_crops": first["generated_training_samples"], "improved": True}]

    for number in count(2):
        output = output_dir / f"round_{number:02d}"
        print(f"Round {number}: teacher {parent.name}, BA {parent_score:.4%}", flush=True)
        prepare_round(data_dir, parent, output, seed=SEED + number - 1, device=device)
        results = train(data_dir, output, device=device, control_dir=FIRST_ROUND / "checkpoints" / "control")
        score = results["stages"][-1]["ensemble"][BEST_METRIC]
        improved = score > parent_score
        history.append({"round": number, "run": output.name, "balanced_accuracy": score,
                        "pseudo_crops": results["generated_training_samples"], "improved": improved})
        write_json(output_dir / "rounds.json", history)
        print(f"Round {number} complete: {score:.4%} BA, change {100 * (score - parent_score):+.4f} pp", flush=True)
        if not improved:
            print(f"Stopped after round {number}; best run {parent.name}", flush=True)
            return history
        parent, parent_score = output, score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Repeat self-training while validation balanced accuracy improves.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--expand-from", type=Path, help="Use these teacher weights for one expansion and train once")
    parser.add_argument("--retain-from", type=Path, help="Reuse selected crops from an earlier expansion by this teacher")
    parser.add_argument("--portions", type=int, default=1)
    parser.add_argument("--crop-seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.expand_from is None:
        run(args.data_dir, args.output_dir)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        prepare_round(
            args.data_dir, args.expand_from, args.output_dir, seed=args.crop_seed,
            device=device, retain_from=args.retain_from, portions=args.portions,
        )
        train(args.data_dir, args.output_dir, device=device, control_dir=FIRST_ROUND / "checkpoints" / "control")
