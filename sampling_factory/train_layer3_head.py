"""Compare a Layer3 + Layer4 classifier with the existing seed-44 ResNet18."""

import json
from functools import partial
from statistics import mean

import torch
from torch.utils.data import DataLoader

from ansamble_experiment.experiment import BEST_METRIC, load_data, make_train_loader
from ansamble_experiment.overfix_experiment import cache_validation, read_checkpoint, train_member, write_json
from sampling_factory.confident import MixedBatchLoader
from sampling_factory.generate import DATA_DIR
from sampling_factory.no_maxpool import (
    best_validation, make_model_pool_after_each_layer,
    make_model_pool_after_each_layer_layer3_head, onecycle_directory,
)
from sampling_factory.targeted_pseudo import sha256, target_recalls
from sampling_factory.train import GeneratedFlowers, load_generated

SEED = 44


def verify_initialization(dropout):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        baseline = make_model_pool_after_each_layer(30, SEED, dropout=dropout).eval()
        rng = torch.get_rng_state()
        candidate = make_model_pool_after_each_layer_layer3_head(30, SEED, dropout=dropout).eval()
        assert torch.equal(torch.get_rng_state(), rng)
        original_state = baseline.state_dict()
        added_state = candidate.backbone.state_dict()
        assert original_state.keys() == added_state.keys()
        for name, value in original_state.items():
            same_part = added_state[name][:, :512] if name == "fc.weight" else added_state[name]
            assert torch.equal(value, same_part), name
        weights = candidate.backbone.fc.weight
        assert weights.shape == (30, 768) and torch.count_nonzero(weights[:, 512:]) == 0
        inputs = torch.randn(2, 3, 112, 112)
        with torch.no_grad():
            reference = baseline(inputs)
        scores = candidate(inputs)
        torch.testing.assert_close(scores, reference, rtol=1e-5, atol=1e-6)
        scores.square().mean().backward()
        assert weights.grad[:, 512:].isfinite().all() and weights.grad[:, 512:].abs().max() > 0
        print("Verified initial predictions and gradients for the 256 extra inputs.", flush=True)
    finally:
        torch.set_num_threads(threads)


def run_comparison(*, variant, model_factory, config_overrides, verify, compare_train=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device("cuda")
    root = onecycle_directory(112)
    source = root.with_name(f"{root.name}_two_conv_stem_pseudo_4000")
    reference = source.with_name(f"{source.name}_pool_after_each_layer")
    output = reference.with_name(f"{reference.name}_{variant}")
    control_config = json.loads((reference / "ensemble_results.json").read_text())["config"]
    for path, key in ((DATA_DIR / "train.csv", "train_csv_sha256"), (source / "new_samples.csv", "new_samples_sha256")):
        if sha256(path) != control_config[key]:
            raise ValueError(f"{path.name} differs from the control")
    if str(torch.__version__) != control_config["torch"]:
        raise ValueError("PyTorch version differs from the control")
    config = {**control_config, "seeds": [SEED], **config_overrides}
    verify(config["dropout"])
    original, raw_val, num_classes = load_data(DATA_DIR, overfix_augmentation=True, image_size=config["image_size"])
    generated = load_generated(DATA_DIR, source)
    val = cache_validation(raw_val)
    assert (len(original), len(generated), len(val.dataset), num_classes) == (2287, 4000, 1144, 30)
    train_loader = MixedBatchLoader(make_train_loader(original, SEED), GeneratedFlowers(
        generated, source / "new_images", original.augmentation,
    ))
    reference_path = reference / f"seed_{SEED}.pt"
    state = read_checkpoint(reference_path)
    reference_history = state["metrics"]["val"]
    steps = config["steps_per_epoch"]
    assert len(reference_history) == config["epochs"] and state["scheduler"]["last_epoch"] == config["epochs"] * steps
    del state

    output.mkdir(exist_ok=True)
    path = output / "results.json"
    checkpoint = output / f"seed_{SEED}.pt"
    if path.is_file():
        results = json.loads(path.read_text())
        if results["config"] != config:
            raise ValueError("Training configuration differs from the saved run")
    else:
        if checkpoint.is_file():
            raise ValueError("Experiment checkpoint exists without a configuration")
        results = {"config": config, "control_dir": reference.name, "stages": []}
        write_json(path, results)
    schedule = config["lr_scheduler"].copy()
    assert schedule.pop("name") == "OneCycleLR"
    scheduler = partial(torch.optim.lr_scheduler.OneCycleLR, **schedule)
    completed = {stage["epochs"] for stage in results["stages"]}

    for target in (60, 200, config["epochs"]):
        if target in completed:
            continue
        train_member(
            SEED, original, val, num_classes=num_classes, end_epoch=target, path=checkpoint,
            device=device, train_loader=train_loader, pseudo_loss_weight=config["pseudo_loss_weight"],
            model_factory=model_factory, scheduler_factory=scheduler,
            dropout=config["dropout"], weight_decay=config["weight_decay"],
        )
        state = read_checkpoint(checkpoint)
        history = state["metrics"]["val"]
        assert len(history) == target and state["scheduler"]["last_epoch"] == target * steps
        histories = {"control": reference_history, variant: history}
        stage = {"epochs": target, **{name: best_validation(records, target) for name, records in histories.items()},
                 "last_50_mean": {name: mean(row[BEST_METRIC] for row in records[target-50:target])
                                  for name, records in histories.items()}}
        results["stages"].append(stage)
        write_json(path, results)
        print(f"Epochs {target}: control {stage['control'][BEST_METRIC]:.2%}, "
              f"{variant} {stage[variant][BEST_METRIC]:.2%}", flush=True)
        del state

    checkpoints = (
        ("control", reference_path, make_model_pool_after_each_layer, control_config["dropout"]),
        (variant, checkpoint, model_factory, config["dropout"]),
    )
    results["best_checkpoints_target_recall"] = {
        name: target_recalls(weights, val, num_classes, device, dropout, model_factory=factory, seed=SEED)
        for name, weights, factory, dropout in checkpoints
    }
    for name in ("control", variant):
        assert abs(results["best_checkpoints_target_recall"][name]["overall"] - results["stages"][-1][name][BEST_METRIC]) < 1e-6
    if compare_train:
        original.augmentation = None
        clean_train = DataLoader(original, batch_size=val.batch_size)
        results["best_checkpoints_clean_train"] = {
            name: target_recalls(
                weights, clean_train, num_classes, device, dropout, model_factory=factory, seed=SEED,
            )
            for name, weights, factory, dropout in checkpoints
        }
    write_json(path, results)


def main():
    run_comparison(
        variant="layer3_head", model_factory=make_model_pool_after_each_layer_layer3_head,
        config_overrides={"classifier": {
            "pooled_stages": ["layer4", "layer3"], "in_features": 768, "extra_weights_init": "zeros",
        }},
        verify=verify_initialization,
    )


if __name__ == "__main__":
    main()
