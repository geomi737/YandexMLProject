"""Train one ResNet18 on the 3,000 class-balanced pseudo-labels."""

import json
from functools import partial
from statistics import mean

import torch

from ansamble_experiment.experiment import BEST_METRIC, load_data, make_train_loader
from ansamble_experiment.overfix_experiment import cache_validation, read_checkpoint, train_member, write_json
from sampling_factory.confident import MixedBatchLoader
from sampling_factory.generate import DATA_DIR
from sampling_factory.no_maxpool import best_validation, make_model_pool_after_each_layer, onecycle_directory
from sampling_factory.targeted_pseudo import sha256, target_recalls
from sampling_factory.train import GeneratedFlowers, load_generated

SEED = 44


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda")
    root = onecycle_directory(112)
    reference = root.with_name(f"{root.name}_two_conv_stem_pseudo_4000_pool_after_each_layer")
    output = reference.with_name(f"{reference.name}_balanced_pseudo_3000")
    generation = json.loads((output / "generation.json").read_text())
    reference_summary = json.loads((reference / "ensemble_results.json").read_text())
    control_config = reference_summary["config"]
    if str(torch.__version__) != control_config["torch"] or sha256(DATA_DIR / "train.csv") != control_config["train_csv_sha256"]:
        raise ValueError("PyTorch version or original data differs from the control")
    if generation["teacher"] != reference.name:
        raise ValueError("Unexpected source for the class-balanced pseudo-labels")
    generated = load_generated(DATA_DIR, output)
    counts = generated.Target.value_counts()
    if set(counts.index) != set(range(30)) or not counts.eq(100).all():
        raise ValueError("Expected 100 pseudo-labels for each of the 30 classes")

    config = {**control_config, "seeds": [SEED], "new_samples_sha256": sha256(output / "new_samples.csv")}
    path = output / "results.json"
    checkpoint = output / f"seed_{SEED}.pt"
    reference_path = reference / f"seed_{SEED}.pt"
    state = read_checkpoint(reference_path)
    reference_history = state["metrics"]["val"]
    steps = config["steps_per_epoch"]
    if len(reference_history) != config["epochs"] or state["scheduler"]["last_epoch"] != config["epochs"] * steps:
        raise ValueError("The matched seed-44 control is incomplete")
    if state["best"]["score"] != max(row[BEST_METRIC] for row in reference_history):
        raise ValueError("The saved control score differs from its history")
    del state

    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Training configuration differs from the saved run")
    else:
        if checkpoint.is_file():
            raise ValueError("Experiment checkpoint exists without a configuration")
        results = {
            "config": config, "control_dir": reference.name,
            "original_training_samples": 2287, "pseudo_training_samples": len(generated),
            "validation_samples": 1144, "stages": [],
        }
        write_json(path, results)
    original, raw_val, num_classes = load_data(DATA_DIR, overfix_augmentation=True, image_size=config["image_size"])
    val = cache_validation(raw_val)
    assert (len(original), len(val.dataset), num_classes) == (2287, 1144, 30)
    pseudo = GeneratedFlowers(generated, output / "new_images", original.augmentation)
    loader = MixedBatchLoader(make_train_loader(original, SEED), pseudo)
    schedule = config["lr_scheduler"].copy()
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
        assert len(history) == target and state["scheduler"]["last_epoch"] == target * steps
        histories = {"control": reference_history, "balanced": history}
        stage = {"epochs": target, **{name: best_validation(records, target) for name, records in histories.items()},
                 "last_50_mean": {name: mean(row[BEST_METRIC] for row in records[target-50:target])
                                  for name, records in histories.items()}}
        results["stages"].append(stage)
        write_json(path, results)
        print(f"Epochs {target}: control {stage['control'][BEST_METRIC]:.2%}, "
              f"balanced {stage['balanced'][BEST_METRIC]:.2%}", flush=True)
        del state

    results["best_checkpoints_target_recall"] = {
        name: target_recalls(weights, val, num_classes, device, config["dropout"])
        for name, weights in (("control", reference_path), ("balanced", checkpoint))
    }
    for name in ("control", "balanced"):
        assert abs(results["best_checkpoints_target_recall"][name]["overall"] - results["stages"][-1][name][BEST_METRIC]) < 1e-6
    write_json(path, results)


if __name__ == "__main__":
    main()
