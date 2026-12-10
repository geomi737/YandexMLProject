"""Mine pseudo-labels for low-recall classes and run a matched fold-0 pilot."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from shutil import copyfile
from statistics import mean

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from ansamble_experiment.experiment import BEST_METRIC, PADDING, load_data, make_train_loader
from ansamble_experiment.overfix_experiment import cache_validation, read_checkpoint, train_member, write_json
from sampling_factory.confident import MixedBatchLoader
from sampling_factory.generate import (
    DATA_DIR, FIELDS, load_bouquets, random_crop_box, source_and_attempt,
)
from sampling_factory.no_maxpool import SEED, best_validation, make_model_pool_after_each_layer, onecycle_directory
from sampling_factory.train import GeneratedFlowers, load_generated

TARGETS = (6, 1, 19, 24, 9, 12, 11)
CROP_SEED = 8123
ATTEMPTS = 128
MIN_CONFIDENCE = 0.85
MIN_VOTES = 4
PER_CLASS_LIMIT = 100
PER_CLASS_BOUQUET_LIMIT = 2
TEACHER_SEEDS = (44, 45, 42, 43, 46)
IMAGE_SIZE = 112


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_box(size, bouquet, seed, attempt):
    return random_crop_box(size, random.Random(f"{seed}:{bouquet}:{attempt}"))


def overlaps(first, second, *, threshold, smaller=False):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    first_area = (x2 - x1) * (y2 - y1)
    second_area = (a2 - a1) * (b2 - b1)
    area = min(first_area, second_area) if smaller else first_area + second_area - intersection
    return intersection > threshold * area


def resize_crop(image, box):
    return ImageOps.pad(
        image.crop(box), (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR, color=PADDING,
    )


@torch.inference_mode()
def score_crops(models, crops, allowed, device):
    tensors = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
    tensors = tensors.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
    indices = torch.arange(len(crops), device=device)
    scores = torch.zeros((len(crops), 30), device=device)
    votes = torch.zeros_like(scores, dtype=torch.int32)
    class_columns = torch.tensor(sorted(allowed), device=device)
    for step, model in enumerate(models, start=1):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            probabilities = model(tensors).float().softmax(1)
        scores += probabilities
        votes.scatter_add_(1, probabilities.argmax(1, keepdim=True), torch.ones_like(votes[:, :1]))
        remaining = len(models) - step
        keep = (scores[:, class_columns] + remaining >= MIN_CONFIDENCE * len(models) - 1e-6) & (
            votes[:, class_columns] + remaining >= MIN_VOTES
        )
        if remaining == 0:
            break

        possible = keep.any(dim=1)
        if not possible.any():
            return []
        tensors, scores, votes, indices = tensors[possible], scores[possible], votes[possible], indices[possible]

    confidence, predicted = (scores / len(models)).max(dim=1)
    support = votes.gather(1, predicted[:, None]).squeeze(1)
    accepted = confidence.ge(MIN_CONFIDENCE) & support.ge(MIN_VOTES) & torch.isin(predicted, class_columns)
    return list(zip(
        indices[accepted].tolist(), predicted[accepted].tolist(), confidence[accepted].tolist(),
        support[accepted].tolist(), strict=True,
    ))


def score_bouquet(bouquet, path, allowed, known, old, models, device):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    previous = [crop_box(image.size, bouquet, seed, attempt) for seed, attempt in old]
    proposals = []
    for attempt in range(ATTEMPTS):
        box = crop_box(image.size, bouquet, CROP_SEED, attempt)
        if any(overlaps(box, reference, threshold=0.8, smaller=True) for reference in known):
            continue
        if any(overlaps(box, reference, threshold=0.55) for reference in previous):
            continue
        proposals.append((attempt, box))

    accepted = []
    for start in range(0, len(proposals), 64):
        batch = proposals[start:start + 64]
        crops = [np.asarray(resize_crop(image, box)) for _, box in batch]
        for index, target, confidence, votes in score_crops(models, crops, allowed, device):
            attempt, box = batch[index]
            accepted.append({
                "Id": f"sf_{bouquet}_{CROP_SEED}_{attempt:05d}", "bouquet_id": bouquet, "Target": target,
                "box": list(box), "confidence": confidence, "votes": votes,
            })
    return {"scored": len(proposals), "candidates": accepted}


def choose_candidates(records, tags):
    selected, selected_boxes = [], defaultdict(list)
    for target in TARGETS:
        by_bouquet = Counter()
        candidates = sorted(
            (row for row in records if row["Target"] == target),
            key=lambda row: (tags[row["bouquet_id"]] != "standard", -row["confidence"], row["Id"]),
        )
        remaining = PER_CLASS_LIMIT
        for pass_number in range(1, PER_CLASS_BOUQUET_LIMIT + 1):
            for row in candidates:
                bouquet = row["bouquet_id"]
                if not remaining:
                    break
                if by_bouquet[bouquet] >= pass_number:
                    continue
                if any(overlaps(row["box"], box, threshold=0.35) for box in selected_boxes[bouquet]):
                    continue
                selected.append(row)
                selected_boxes[bouquet].append(row["box"])
                by_bouquet[bouquet] += 1
                remaining -= 1
    return selected


def export_crops(output, source, previous, selected, bouquets):
    retained = previous.sample(frac=1, random_state=CROP_SEED)
    removed = set()
    grouped = {int(target): list(group.Id) for target, group in retained.groupby("Target") if target not in TARGETS}
    for _ in selected:
        largest = max(grouped, key=lambda target: len(grouped[target]))
        removed.add(grouped[largest].pop())
    combined = previous.loc[~previous.Id.isin(removed)].to_dict("records")
    combined.extend({"Id": row["Id"], "Target": row["Target"], "fold": 3} for row in selected)
    assert len(combined) == len(previous) and len({row["Id"] for row in combined}) == len(combined)
    by_name = {row["Id"]: row for row in selected}
    by_bouquet = defaultdict(list)
    images = output / "new_images"
    images.mkdir(exist_ok=True)
    for row in combined:
        image_id = row["Id"]
        if image_id in by_name:
            new = by_name[image_id]
            by_bouquet[new["bouquet_id"]].append(new)
        else:
            destination = images / f"{image_id}.jpg"
            if not destination.is_file():
                temporary = images / f"{image_id}.tmp"
                copyfile(source / "new_images" / f"{image_id}.jpg", temporary)
                temporary.replace(destination)
    for bouquet, rows in by_bouquet.items():
        with Image.open(bouquets[bouquet][0]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        for row in rows:
            image_id = row["Id"]
            temporary = images / f"{image_id}.tmp"
            resize_crop(image, row["box"]).save(temporary, format="JPEG", quality=95, subsampling=0)
            temporary.replace(images / f"{image_id}.jpg")

    path = output / "new_samples.csv"
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(combined, columns=FIELDS).to_csv(temporary, index=False)
    temporary.replace(path)


def mine(output, source, reference, device):
    output.mkdir(exist_ok=True)
    generation_path = output / "generation.json"
    if generation_path.is_file():
        return load_generated(DATA_DIR, output)

    bouquets, heldout, num_classes = load_bouquets(DATA_DIR)
    classes = pd.read_csv(DATA_DIR / "classes.csv").set_index("Target")
    composition = pd.read_csv(DATA_DIR / "train_bouquet_composition.csv").set_index("bouquet_id")
    focus = {
        bouquet: {class_id for class_id in TARGETS
                  if class_id in allowed and composition.at[bouquet, classes.at[class_id, "label_id"]] == 1}
        for bouquet, (_, allowed) in bouquets.items()
    }
    focus = {bouquet: allowed for bouquet, allowed in focus.items() if allowed}
    assert not heldout.intersection(focus)

    boxes = pd.read_csv(DATA_DIR / "train_crop_bouquets.csv").merge(
        pd.read_csv(DATA_DIR / "train_attributes.csv", usecols=["Id", "dataset_tag"]), on="Id", validate="one_to_one",
    )
    tags = boxes.groupby("bouquet_id").dataset_tag.first().to_dict()
    known = {
        bouquet: list(group[["x_min", "y_min", "x_max", "y_max"]].itertuples(index=False, name=None))
        for bouquet, group in boxes.groupby("bouquet_id")
        if bouquet in focus
    }
    previous = load_generated(DATA_DIR, source)
    previous_by_bouquet = defaultdict(list)
    for image_id in previous.Id:
        bouquet, seed, attempt = source_and_attempt(image_id)
        previous_by_bouquet[bouquet].append((seed, attempt))

    rules = {
        "targets": list(TARGETS), "crop_seed": CROP_SEED, "attempts_per_bouquet": ATTEMPTS,
        "teacher_seeds": list(TEACHER_SEEDS), "minimum_confidence": MIN_CONFIDENCE, "minimum_votes": MIN_VOTES,
        "limit_per_class": PER_CLASS_LIMIT, "limit_per_class_per_bouquet": PER_CLASS_BOUQUET_LIMIT,
        "candidate_bouquets": len(focus), "heldout_bouquets": len(heldout),
        "previous_csv_sha256": sha256(source / "new_samples.csv"),
    }
    rules_path = output / "selection_rules.json"
    if rules_path.is_file() and json.loads(rules_path.read_text()) != rules:
        raise ValueError("Selection rules differ from the saved run")
    write_json(rules_path, rules)
    cache = output / "candidate_scores"
    cache.mkdir(exist_ok=True)
    models = []
    for seed in TEACHER_SEEDS:
        checkpoint = read_checkpoint(reference / f"seed_{seed}.pt")["best"]
        model = make_model_pool_after_each_layer(num_classes, seed, dropout=0.4).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        models.append(model.to(device=device, memory_format=torch.channels_last))

    scored, records = 0, []
    print(f"Mining {len(focus)} training bouquets with the target flowers · up to {ATTEMPTS * len(focus):,} crops", flush=True)
    for index, (bouquet, allowed) in enumerate(focus.items(), start=1):
        path = cache / f"{bouquet}.json"
        if path.is_file():
            record = json.loads(path.read_text())
        else:
            record = score_bouquet(
                bouquet, bouquets[bouquet][0], allowed, known[bouquet], previous_by_bouquet[bouquet], models, device,
            )
            write_json(path, record)
        records.extend(record["candidates"])
        scored += record["scored"]
        if index % 40 == 0 or index == len(focus):
            print(f"{index}/{len(focus)} bouquets · {scored:,} scored · {len(records):,} accepted candidates", flush=True)

    selected = choose_candidates(records, tags)
    if not selected:
        raise RuntimeError("The ensemble found no crops above the configured thresholds")
    assert all(row["Target"] in focus[row["bouquet_id"]] for row in selected)
    export_crops(output, source, previous, selected, bouquets)
    write_json(output / "farmed_samples.json", selected)
    write_json(generation_path, {
        **rules, "attempted_crops": ATTEMPTS * len(focus), "scored_crops": scored,
        "passing_candidates": len(records), "new_crops": len(selected), "total_crops": len(previous),
        "selected_bouquets": len({row["bouquet_id"] for row in selected}),
        "new_by_tag": dict(Counter(tags[row["bouquet_id"]] for row in selected)),
        "new_by_class": {str(target): sum(row["Target"] == target for row in selected) for target in TARGETS},
    })
    for target in TARGETS:
        picked = [row for row in selected if row["Target"] == target]
        print(classes.at[target, "label_ru"], len(picked), "crops from",
              len({row["bouquet_id"] for row in picked}), "bouquets", flush=True)
    return load_generated(DATA_DIR, output)


@torch.inference_mode()
def target_recalls(path, val, num_classes, device, dropout, *, model_factory=make_model_pool_after_each_layer, seed=SEED):
    model = model_factory(num_classes, seed, dropout=dropout).eval()
    model.load_state_dict(read_checkpoint(path)["best"]["model_state_dict"])
    model.to(device=device, memory_format=torch.channels_last)
    prediction, labels = [], []
    for images, target in val:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            prediction.append(model(images.to(device)).argmax(1).cpu())
        labels.append(target)
    actual = torch.cat(labels)
    correct = torch.cat(prediction).eq(actual)
    recalls = [correct[actual.eq(class_id)].float().mean().item() for class_id in range(num_classes)]
    return {"overall": mean(recalls), "target_mean": mean(recalls[i] for i in TARGETS),
            "classes": {str(i): recalls[i] for i in TARGETS}}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda")
    root = onecycle_directory(IMAGE_SIZE)
    source = root.with_name(f"{root.name}_two_conv_stem_pseudo_4000")
    reference = source.with_name(f"{source.name}_pool_after_each_layer")
    output = reference.with_name(f"{reference.name}_targeted_pseudo")
    control = json.loads((reference / "results.json").read_text())["config"]
    if str(torch.__version__) != control["torch"] or sha256(DATA_DIR / "train.csv") != control["train_csv_sha256"]:
        raise ValueError("PyTorch version or original data differs from the control")
    if sha256(source / "new_samples.csv") != control["new_samples_sha256"]:
        raise ValueError("Original pseudo-label pool differs from the control")
    generated = mine(output, source, reference, device)
    if len(generated) != 4000:
        raise ValueError("The size of the pseudo-label pool differs from the control")

    config = {**control, "new_samples_sha256": sha256(output / "new_samples.csv"), "targeted_classes": list(TARGETS)}
    path = output / "results.json"
    checkpoint = output / f"seed_{SEED}.pt"
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Training configuration differs from the saved run")
    else:
        results = {"config": config, "baseline_dir": reference.name, "stages": []}
        write_json(path, results)
    original, raw_val, num_classes = load_data(DATA_DIR, overfix_augmentation=True, image_size=IMAGE_SIZE)
    val = cache_validation(raw_val)
    assert (len(original), len(val.dataset), num_classes) == (2287, 1144, 30)
    pseudo = GeneratedFlowers(generated, output / "new_images", original.augmentation)
    loader = MixedBatchLoader(make_train_loader(original, SEED), pseudo)
    reference_path = reference / f"seed_{SEED}.pt"
    reference_history = read_checkpoint(reference_path)["metrics"]["val"]
    assert len(reference_history) == control["epochs"]
    schedule = control["lr_scheduler"].copy()
    assert schedule.pop("name") == "OneCycleLR"
    scheduler = partial(torch.optim.lr_scheduler.OneCycleLR, **schedule)
    completed = {stage["epochs"] for stage in results["stages"]}

    for target in (60, 200, config["epochs"]):
        if target in completed:
            continue
        train_member(
            SEED, original, val, num_classes=num_classes, end_epoch=target, path=checkpoint,
            device=device, train_loader=loader, pseudo_loss_weight=config["pseudo_loss_weight"],
            model_factory=make_model_pool_after_each_layer, scheduler_factory=scheduler,
        )
        state = read_checkpoint(checkpoint)
        history = state["metrics"]["val"]
        assert len(history) == target and state["scheduler"]["last_epoch"] == target * config["steps_per_epoch"]
        histories = {"control": reference_history, "targeted": history}
        stage = {"epochs": target, **{name: best_validation(records, target) for name, records in histories.items()},
                 "last_50_mean": {name: mean(row[BEST_METRIC] for row in records[target-50:target])
                                  for name, records in histories.items()}}
        results["stages"].append(stage)
        write_json(path, results)
        print(f"Epochs {target}: control {stage['control'][BEST_METRIC]:.2%}, "
              f"targeted {stage['targeted'][BEST_METRIC]:.2%}", flush=True)
        del state

    results["best_checkpoints_target_recall"] = {
        name: target_recalls(folder, val, num_classes, device, config["dropout"])
        for name, folder in (("control", reference_path), ("targeted", checkpoint))
    }
    for name in ("control", "targeted"):
        assert abs(results["best_checkpoints_target_recall"][name]["overall"] - results["stages"][-1][name][BEST_METRIC]) < 1e-6
    write_json(path, results)


if __name__ == "__main__":
    main()
