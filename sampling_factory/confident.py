import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from torch.utils.data import DataLoader

from TrainingUtils import MixedBatchLoader
from ansamble_experiment.experiment import (
    BATCH_SIZE, BEST_METRIC, IMAGE_SIZE, LEARNING_RATE, SAMPLING_POWER, STEPS_PER_EPOCH,
    DataModel, load_data, make_train_loader,
)
from ansamble_experiment.overfix_experiment import (
    DROPOUT, WEIGHT_DECAY, OUTPUT_DIR as TEACHER_DIR,
    cache_validation, evaluate_stage, load_ensemble, read_checkpoint, train_member, write_json,
)
from sampling_factory.generate import DATA_DIR, FACTORY_DIR, FIELDS, source_and_attempt
from sampling_factory.train import GeneratedFlowers, SEEDS, load_generated

OUTPUT_DIR = FACTORY_DIR / "confident_070"
CONFIDENCE = 0.70
MIN_VOTES = 4
MAX_PER_BOUQUET = 4
PSEUDO_BATCH_SIZE = 4
PSEUDO_LOSS_WEIGHT = 0.2
EPOCHS = 500


@torch.inference_mode()
def prediction_votes(teacher, images):
    probabilities = torch.stack([model(images).float().softmax(1) for model in teacher.models])
    confidence, classes = probabilities.mean(0).max(1)
    votes = probabilities.argmax(2).eq(classes).sum(0)
    return confidence, classes, votes


@torch.inference_mode()
def score_candidates(rows, image_dir, teacher, device):
    loader = DataLoader(GeneratedFlowers(rows, image_dir, augmentation=None), batch_size=2 * BATCH_SIZE)
    scores = []
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        for images, labels in loader:
            images = images.to(device)
            confidence, classes, votes = prediction_votes(teacher, images)
            keep = (classes.cpu() == labels) & (confidence.cpu() >= CONFIDENCE) & (votes.cpu() >= MIN_VOTES)
            scores.extend(confidence.cpu().masked_fill(~keep, -1).tolist())
    return scores


def prepare_samples(data_dir, output_dir, device):
    csv_path = output_dir / "new_samples.csv"
    summary_path = output_dir / "generation.json"
    image_dir = output_dir / "new_images"
    if csv_path.is_file() and summary_path.is_file():
        return load_generated(data_dir, output_dir)
    if any(path.exists() for path in (csv_path, summary_path, image_dir)):
        raise FileExistsError("Incomplete crop export. Use a separate output directory.")

    boxes = pd.read_csv(data_dir / "train_crop_bouquets.csv", usecols=["Id", "bouquet_id"])
    attributes = pd.read_csv(data_dir / "train_attributes.csv", usecols=["Id", "arrangement_type"])
    types = boxes.merge(attributes, on="Id", validate="one_to_one")
    if types.groupby("bouquet_id").arrangement_type.nunique().gt(1).any():
        raise ValueError("Inconsistent arrangement type within a bouquet")
    arrangement = types.drop_duplicates("bouquet_id").set_index("bouquet_id").arrangement_type
    num_classes = len(pd.read_csv(data_dir / "classes.csv"))
    teacher, checkpoints = load_ensemble(TEACHER_DIR / "checkpoints", num_classes=num_classes)
    teacher.to(device=device, memory_format=torch.channels_last)

    candidates = []
    for folder, kind in (("crops_2000", "mixed"), ("mono_2000", "mono")):
        source_dir = FACTORY_DIR / folder
        rows = load_generated(data_dir, source_dir)
        rows["bouquet"] = rows.Id.map(lambda image_id: source_and_attempt(image_id)[0])
        rows = rows[rows.bouquet.map(arrangement).eq(kind)].copy()
        rows["score"] = score_candidates(rows, source_dir / "new_images", teacher, device)
        candidates.append(rows[rows.score.ge(CONFIDENCE)].assign(folder=folder, arrangement=kind))

    accepted = pd.concat(candidates, ignore_index=True)
    if set(accepted.arrangement) != {"mono", "mixed"} or not accepted.Id.is_unique:
        raise ValueError("Expected distinct confident crops from both mono and mixed bouquets")
    chosen = accepted.sort_values(["score", "Id"], ascending=[False, True])
    chosen = chosen.groupby("bouquet", sort=False).head(MAX_PER_BOUQUET)
    with TemporaryDirectory(dir=output_dir) as temporary:
        temporary = Path(temporary)
        staged_images = temporary / image_dir.name
        staged_images.mkdir()
        for row in chosen.itertuples(index=False):
            filename = f"{row.Id}.jpg"
            copyfile(FACTORY_DIR / row.folder / "new_images" / filename, staged_images / filename)
        chosen.loc[:, list(FIELDS)].to_csv(temporary / csv_path.name, index=False)
        staged_images.replace(image_dir)
        (temporary / csv_path.name).replace(csv_path)

    write_json(summary_path, {
        "min_confidence": CONFIDENCE,
        "min_votes": MIN_VOTES,
        "max_per_bouquet": MAX_PER_BOUQUET,
        "passing_by_type": accepted.arrangement.value_counts().to_dict(),
        "selected_by_type": chosen.arrangement.value_counts().to_dict(),
        "selected_bouquets": int(chosen.bouquet.nunique()),
        "selected_classes": int(chosen.Target.nunique()),
        "teacher_checkpoint_epochs": [checkpoint["epoch"] for checkpoint in checkpoints],
    })
    print(f"Selected {len(chosen)} confident crops from {chosen.bouquet.nunique()} bouquets", flush=True)
    return load_generated(data_dir, output_dir)


@dataclass
class PseudoTrainer(DataModel):
    """Keep the original pseudo-training defaults for existing experiments."""

    pseudo_loss_weight: float = PSEUDO_LOSS_WEIGHT


def control_checkpoints(control_dir, base_config, original, val, num_classes, device):
    prior = json.loads((TEACHER_DIR / "results.json").read_text())["config"]
    if prior["seeds"] != list(SEEDS[1:]) or any(prior.get(key) != value for key, value in base_config.items()):
        raise ValueError("The four saved control runs use a different training configuration")
    control_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS[1:]:
        target = TEACHER_DIR / "checkpoints" / f"seed_{seed}.pt"
        link = control_dir / target.name
        saved = read_checkpoint(target)
        if len(saved["metrics"]["val"]) != EPOCHS:
            raise ValueError(f"Incomplete control checkpoint for seed {seed}")
        if not link.exists():
            link.symlink_to(os.path.relpath(target, control_dir))
        if link.resolve() != target.resolve():
            raise ValueError(f"Unexpected control checkpoint for seed {seed}")

    extra = control_dir / f"seed_{SEEDS[0]}.pt"
    train_member(SEEDS[0], original, val, num_classes=num_classes, end_epoch=EPOCHS,
                 path=extra, device=device)
    return evaluate_stage(control_dir, val, num_classes, device, stages_seeds=SEEDS,
                          reference_checkpoint=None)


def run(data_dir, output_dir, *, device=None, control_dir=None):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rows = prepare_samples(data_dir, output_dir, device)
    original, val, num_classes = load_data(data_dir, overfix_augmentation=True)
    val = cache_validation(val)
    pseudo = GeneratedFlowers(rows, output_dir / "new_images", original.augmentation)

    base_config = {
        "dropout": DROPOUT, "weight_decay": WEIGHT_DECAY, "epochs": EPOCHS,
        "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE, "steps_per_epoch": STEPS_PER_EPOCH,
        "learning_rate": LEARNING_RATE, "sampling_power": SAMPLING_POWER, "validation_fold": 0,
        "selection_metric": BEST_METRIC, "device": str(device), "torch": str(torch.__version__),
        "train_csv_sha256": hashlib.sha256((data_dir / "train.csv").read_bytes()).hexdigest(),
    }
    config = {
        **base_config, "seeds": list(SEEDS), "pseudo_batch_size": PSEUDO_BATCH_SIZE,
        "pseudo_loss_weight": PSEUDO_LOSS_WEIGHT,
        "new_samples_sha256": hashlib.sha256((output_dir / "new_samples.csv").read_bytes()).hexdigest(),
    }
    path = output_dir / "results.json"
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Saved run configuration differs. Use a separate output directory.")
    else:
        results = {"config": config, "original_training_samples": len(original),
                   "generated_training_samples": len(pseudo), "validation_samples": len(val.dataset),
                   "num_classes": num_classes, "stages": []}
        write_json(path, results)
    if "control" not in results:
        if control_dir is None:
            control_dir = output_dir / "checkpoints" / "control"
        results["control"] = control_checkpoints(
            Path(control_dir), base_config, original, val, num_classes, device,
        )
        write_json(path, results)
    print(f"Control: {results['control']['ensemble'][BEST_METRIC]:.2%} BA", flush=True)

    checkpoint_dir = output_dir / "checkpoints" / "pseudo"
    complete = {stage["epochs_per_member"] for stage in results["stages"]}
    for epoch in (60, 200, EPOCHS):
        if epoch in complete:
            continue
        for seed in SEEDS:
            train_loader = MixedBatchLoader(make_train_loader(original, seed), pseudo)
            train_member(
                seed, original, val, num_classes=num_classes, end_epoch=epoch,
                path=checkpoint_dir / f"seed_{seed}.pt", device=device,
                train_loader=train_loader, pseudo_loss_weight=PSEUDO_LOSS_WEIGHT,
            )
        stage = {"epochs_per_member": epoch, **evaluate_stage(
            checkpoint_dir, val, num_classes, device, stages_seeds=SEEDS, reference_checkpoint=None,
        )}
        results["stages"].append(stage)
        write_json(path, results)
        print(f"Stage {epoch}: {stage['ensemble'][BEST_METRIC]:.2%} BA", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train with separate loss for confident pseudo-labels.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    options = parser.parse_args()
    run(options.data_dir, options.output_dir)
