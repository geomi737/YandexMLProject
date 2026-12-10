"""Build an equal-quota pseudo-label pool with the strongest saved ensemble."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from ansamble_experiment.overfix_experiment import read_checkpoint, write_json
from sampling_factory.generate import DATA_DIR, FIELDS, load_bouquets
from sampling_factory.no_maxpool import make_model_pool_after_each_layer, onecycle_directory
from sampling_factory.targeted_pseudo import (
    MIN_CONFIDENCE, MIN_VOTES, TEACHER_SEEDS, crop_box, overlaps, resize_crop, score_crops,
)
from sampling_factory.train import load_generated

QUOTA = 100
CROP_SEED = 8510
ROUNDS = ((160, 96), (384, 256), (768, 384), (1280, 512))
MAX_PER_BOUQUET_CLASS = 4


def surrounding_box(size, anchor, rng):
    width, height = size
    x1, y1, x2, y2 = anchor
    anchor_w, anchor_h = x2 - x1, y2 - y1
    scale = rng.uniform(0.65, 1.65)
    center_x = (x1 + x2) / 2 + rng.uniform(-0.9, 0.9) * anchor_w
    center_y = (y1 + y2) / 2 + rng.uniform(-0.9, 0.9) * anchor_h
    out_w = min(width, max(8, round(anchor_w * scale * rng.uniform(.85, 1.15))))
    out_h = min(height, max(8, round(anchor_h * scale * rng.uniform(.85, 1.15))))
    left = min(width - out_w, max(0, round(center_x - out_w / 2)))
    top = min(height - out_h, max(0, round(center_y - out_h / 2)))
    return left, top, left + out_w, top + out_h


def score_bouquet(bouquet, path, allowed, annotations, previous, models, device, round_index):
    random_count, guided_count = ROUNDS[round_index]
    seed = CROP_SEED + round_index
    known = [box for _, box in annotations]
    anchors = [box for label, box in annotations if label in allowed]
    anchors.extend(row["box"] for row in previous if row["Target"] in allowed)
    rng = random.Random(f"{seed}:{bouquet}:anchors")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    proposals = {}
    locations = [crop_box(image.size, bouquet, seed, attempt) for attempt in range(random_count)]
    for _ in range(guided_count):
        if anchors:
            locations.append(surrounding_box(image.size, rng.choice(anchors), rng))

    for attempt, box in enumerate(locations):
        if not any(overlaps(box, reference, threshold=0.60) for reference in known):
            proposals.setdefault(box, attempt)
    proposals = list(proposals.items())

    accepted = []
    for start in range(0, len(proposals), 64):
        batch = proposals[start:start+64]
        crops = [np.asarray(resize_crop(image, box)) for box, _ in batch]
        for index, target, confidence, votes in score_crops(models, crops, allowed, device):
            box, attempt = batch[index]
            accepted.append({
                "Id": f"sf_{bouquet}_{seed}_{attempt:05d}", "bouquet_id": bouquet, "Target": target,
                "box": list(box), "confidence": confidence, "votes": votes,
                "proposal": "random" if attempt < random_count else "near_anchor",
            })
    return {"scored": len(proposals), "candidates": accepted}


def choose_candidates(records, ordered_targets, tags):
    by_class = defaultdict(list)
    for row in records:
        by_class[row["Target"]].append(row)
    result, selected_at = [], defaultdict(list)
    for label in ordered_targets:
        counts = Counter()
        found = 0
        candidates = sorted(by_class[label], key=lambda row: (
            tags[row["bouquet_id"]] != "standard", -row["confidence"], row["Id"],
        ))
        for allowance in range(1, MAX_PER_BOUQUET_CLASS + 1):
            for row in candidates:
                if found == QUOTA:
                    break
                bouquet, box = row["bouquet_id"], row["box"]
                if counts[bouquet] >= allowance:
                    continue
                if any(overlaps(box, prior, threshold=0.35) for prior in selected_at[bouquet]):
                    continue
                result.append(row)
                found += 1
                counts[bouquet] += 1
                selected_at[bouquet].append(box)
    return result


def metadata():
    bouquets, heldout, num_classes = load_bouquets(DATA_DIR)
    labels = pd.read_csv(DATA_DIR / "classes.csv").set_index("Target")
    composition = pd.read_csv(DATA_DIR / "train_bouquet_composition.csv").set_index("bouquet_id")
    focus = {
        bouquet: {class_id for class_id in allowed if composition.at[bouquet, labels.at[class_id, "label_id"]] == 1}
        for bouquet, (_, allowed) in bouquets.items()
    }
    focus = {bouquet: allowed for bouquet, allowed in focus.items() if allowed}
    annotations = pd.read_csv(DATA_DIR / "train_crop_bouquets.csv").merge(
        pd.read_csv(DATA_DIR / "train.csv", usecols=["Id", "Target"]), on="Id", validate="one_to_one",
    ).merge(
        pd.read_csv(DATA_DIR / "train_attributes.csv", usecols=["Id", "dataset_tag"]), on="Id", validate="one_to_one",
    )
    by_bouquet = annotations.groupby("bouquet_id")
    tags = by_bouquet.dataset_tag.first().to_dict()
    locations = {
        bouquet: [(label, (x1,y1,x2,y2)) for label, x1,y1,x2,y2 in group[
            ["Target", "x_min", "y_min", "x_max", "y_max"]
        ].itertuples(index=False, name=None)]
        for bouquet, group in by_bouquet if bouquet in focus
    }
    assert set(focus).isdisjoint(heldout)
    return bouquets, focus, locations, tags, labels, num_classes, heldout


def export_pool(output, selected, bouquets):
    grouped = defaultdict(list)
    for row in selected:
        grouped[row["bouquet_id"]].append(row)
    images = output / "new_images"
    if not images.is_dir():
        with TemporaryDirectory(dir=output) as temp:
            staging = Path(temp) / "new_images"
            staging.mkdir()
            for bouquet, rows in grouped.items():
                with Image.open(bouquets[bouquet][0]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                for row in rows:
                    resize_crop(image, row["box"]).save(
                        staging / f"{row['Id']}.jpg", format="JPEG", quality=95, subsampling=0,
                    )
            staging.replace(images)
    frame = pd.DataFrame([{"Id": row["Id"], "Target": row["Target"], "fold": 3} for row in selected], columns=FIELDS)
    if {path.stem for path in images.glob("*.jpg")} != set(frame.Id):
        raise ValueError("Selected crop IDs and exported crop files differ")
    temporary = output / "new_samples.tmp"
    frame.to_csv(temporary, index=False)
    temporary.replace(output / "new_samples.csv")
    write_json(output / "farmed_samples.json", selected)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda")
    root = onecycle_directory(112)
    reference = root.with_name(f"{root.name}_two_conv_stem_pseudo_4000_pool_after_each_layer")
    output = reference.with_name(f"{reference.name}_balanced_pseudo_3000")
    output.mkdir(exist_ok=True)
    metadata_path = output / "generation.json"
    if metadata_path.is_file():
        counts = load_generated(DATA_DIR, output).Target.value_counts()
        assert len(counts) == 30 and counts.eq(QUOTA).all()
        print(f"Verified the completed pool: {counts.sum()} crops", flush=True)
        return
    bouquets, focus, annotations, tags, labels, num_classes, heldout = metadata()
    coverage = Counter(label for allowed in focus.values() for label in allowed)
    ordering = sorted(coverage, key=lambda label: (coverage[label], label))
    assert set(ordering) == set(range(num_classes))
    models = []
    epochs = []
    for seed in TEACHER_SEEDS:
        checkpoint = read_checkpoint(reference / f"seed_{seed}.pt")["best"]
        model = make_model_pool_after_each_layer(num_classes, seed, dropout=0.4).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        models.append(model.to(device=device, memory_format=torch.channels_last))
        epochs.append(checkpoint["epoch"])
    rules = {
        "teacher": reference.name, "teacher_seeds": list(TEACHER_SEEDS), "teacher_epochs": epochs,
        "teacher_balanced_accuracy": json.loads((reference/"ensemble_results.json").read_text())["ensemble"]["Recall macro"],
        "quota_per_class": QUOTA, "crop_seed": CROP_SEED, "rounds": [list(round_) for round_ in ROUNDS],
        "minimum_confidence": MIN_CONFIDENCE, "minimum_votes": MIN_VOTES,
        "max_per_bouquet_per_class": MAX_PER_BOUQUET_CLASS, "training_bouquets": len(bouquets),
        "heldout_bouquets": len(heldout),
    }
    rules_path = output / "selection_rules.json"
    if rules_path.is_file() and rules != json.loads(rules_path.read_text()):
        raise ValueError("Selection rules differ from the saved run")
    write_json(rules_path, rules)
    records, previously = [], defaultdict(list)
    selected, scored = [], 0
    history = []
    for round_index in range(len(ROUNDS)):
        counts = Counter(row["Target"] for row in selected)
        missing = {label for label in ordering if counts[label] < QUOTA}
        sources = [(bouquet, allowed & missing) for bouquet, allowed in focus.items() if allowed & missing]
        sources.sort(key=lambda pair: (6 not in pair[1], 24 not in pair[1], pair[0]))
        cache = output / f"round_{round_index + 1:02d}"
        cache.mkdir(exist_ok=True)
        print(f"Round {round_index + 1}: {len(sources)} bouquets for {len(missing)} classes", flush=True)
        for index, (bouquet, allowed) in enumerate(sources, start=1):
            path = cache / f"{bouquet}.json"
            if path.is_file():
                record = json.loads(path.read_text())
                assert sorted(allowed) == record["classes"]
            else:
                record = score_bouquet(
                    bouquet, bouquets[bouquet][0], allowed, annotations[bouquet], previously[bouquet], models,
                    device, round_index,
                )
                record["classes"] = sorted(allowed)
                write_json(path, record)
            scored += record["scored"]
            records.extend(record["candidates"])
            previously[bouquet].extend(record["candidates"])
            if index % 100 == 0 or index == len(sources):
                print(f"{index}/{len(sources)} bouquets · {scored:,} scored · {len(records):,} passed", flush=True)

        selected = choose_candidates(records, ordering, tags)
        counts = Counter(row["Target"] for row in selected)
        history.append({"round": round_index + 1, "scored": scored, "passing_candidates": len(records),
                        "counts": {str(label): counts[label] for label in ordering}})
        write_json(output / "progress.json", history)
        missing_summary = {labels.at[label, "label_ru"]: counts[label] for label in ordering if counts[label] < QUOTA}
        print(f"Selected {len(selected):,}/{QUOTA * num_classes:,}; below quota: {missing_summary}", flush=True)
        if not missing_summary:
            break

    if len(selected) != QUOTA * num_classes:
        raise RuntimeError("Some classes remain below their quota; candidate progress is available.")
    assert len({row["Id"] for row in selected}) == QUOTA * num_classes
    assert all(row["Target"] in focus[row["bouquet_id"]] for row in selected)
    export_pool(output, selected, bouquets)
    rows = load_generated(DATA_DIR, output)
    assert rows.Target.value_counts().eq(QUOTA).all()
    write_json(metadata_path, {
        **rules, "scored_crops": scored, "passing_candidates": len(records), "total_crops": len(rows),
        "selected_bouquets": len({row["bouquet_id"] for row in selected}),
        "by_class": {str(label): int(quota) for label, quota in rows.Target.value_counts(sort=False).items()},
        "bouquets_by_class": {str(label): len({row["bouquet_id"] for row in selected if row["Target"] == label})
                              for label in ordering},
        "by_tag": dict(Counter(tags[row["bouquet_id"]] for row in selected)),
    })
    print(f"Verified {len(rows):,} pseudo-labeled crops from {num_classes} classes", flush=True)


if __name__ == "__main__":
    main()
