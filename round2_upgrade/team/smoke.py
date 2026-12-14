"""Exercise the actual e5d37d1a training loop on CPU without changing the checkout."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = "e5d37d1ae14566f34861134167b3609ba38d2ae1"
PATCH = HERE / "sharpness.patch"


def export(path):
    factory = path / "sampling_factory"
    factory.mkdir()
    (factory / "__init__.py").touch()
    for module in (
        "train_multitask",
        "cct_112",
        "convnext_112",
        "looped_cct_112",
        "resnet18_ms_attn",
        "se_densenet121_112",
    ):
        name = f"sampling_factory/{module}.py"
        blob = subprocess.check_output(
            ["git", "cat-file", "blob", f"{REV}:{name}"], cwd=ROOT
        )
        (path / name).write_bytes(blob)
    trainer = factory / "train_multitask.py"
    shutil.copyfile(trainer, factory / "original.py")
    subprocess.run(["git", "apply", "--check", str(PATCH)], cwd=path, check=True)
    subprocess.run(["git", "apply", str(PATCH)], cwd=path, check=True)

    # The source branch omits ansamble_experiment. Use the local project's
    # helpers only in this temporary tree, including its equivalent R18 factory.
    support = path / "ansamble_experiment"
    support.mkdir()
    (support / "__init__.py").touch()
    shutil.copyfile(
        ROOT / "sampling_factory/multitask_support.py", support / "experiment.py"
    )
    (support / "overfix_experiment.py").write_text(
        "from .experiment import cache_validation, write_json\n"
    )
    (factory / "no_maxpool.py").write_text(
        "from ansamble_experiment.experiment import make_model_pool_after_each_layer\n"
        "def make_resnet34_pool_after_each_layer(*args, **kwargs): raise NotImplementedError\n"
    )
    help_text = subprocess.check_output(
        [sys.executable, "-B", str(trainer), "--help"], cwd=path
    )
    assert b"--sharpness-p" in help_text
    return trainer


def dataset(path):
    data = ROOT / "flower-atlas-train"
    pseudo = ROOT / "baseline_experiments/r2_pseudo_restored/fold_0"
    (path / "train").mkdir()
    (path / "new_images").mkdir()
    train = pd.read_csv(data / "train.csv").groupby("fold").head(3)
    train.to_csv(path / "train.csv", index=False)
    attrs = pd.read_csv(data / "train_attributes.csv")
    attrs[attrs.Id.isin(train.Id)].to_csv(path / "train_attributes.csv", index=False)
    shutil.copyfile(data / "classes.csv", path / "classes.csv")
    samples = pd.read_csv(pseudo / "new_samples.csv").head(4)
    samples.to_csv(path / "new_samples.csv", index=False)
    for base, folder, ids in (
        (data, "train", train.Id),
        (pseudo, "new_images", samples.Id),
    ):
        for ident in ids:
            shutil.copyfile(
                base / folder / f"{ident}.jpg", path / folder / f"{ident}.jpg"
            )


def load(file):
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.STEPS_PER_EPOCH = 1
    return module


def check_filter(m):
    state = torch.get_rng_state()
    x = torch.zeros(256, 3, 5, 5)
    x[:, :, 2, 2] = 0.4
    assert m.random_sharpness(x, 0, None) is x

    def draw():
        return m.random_sharpness(x, 0.5, torch.Generator().manual_seed(7))

    result = draw()
    assert torch.equal(result, draw())
    assert torch.equal(state, torch.get_rng_state())
    peak = result[:, 0, 2, 2]
    assert (peak < 0.4).any() and (peak > 0.4).any() and (peak == 0.4).any()
    assert torch.equal(result[:, :, 0], x[:, :, 0])
    for p in (-1, 1.1, float("nan")):
        try:
            m.run(None, None, torch.device("cpu"), sharpness_p=p)
        except ValueError as exc:
            assert "sharpness" in str(exc)
        else:
            raise AssertionError("Invalid sharpness accepted")


def one_step(m, path, name, model="resnet18", **kw):
    out = path / name
    m.run(
        path,
        out,
        torch.device("cpu"),
        epochs=1,
        batch_size=2,
        num_workers=0,
        pseudo_dir=path,
        pseudo_batch_size=2,
        use_bf16=False,
        backbone_name=model,
        head_mode="parallel",
        aux_weights=(0.1, 0, 0),
        mixup_alpha=0.4,
        cutmix_alpha=1.0,
        mixup_off_last=0,
        **kw,
    )
    config = json.loads((out / "results.json").read_text())["config"]
    assert config.get("sharpness_p", 0) == kw.get("sharpness_p", 0)
    state = torch.load(out / "seed_42.pt", map_location="cpu", weights_only=True)
    assert len(state["metrics"]["val"]) == 1
    return config, state["model"]


def smoke(path):
    trainer = export(path)
    dataset(path)
    sys.path.insert(0, str(path))
    original = load(trainer.with_name("original.py"))
    m = load(trainer)
    check_filter(m)
    config, baseline = one_step(original, path, "before")
    config_off, control = one_step(m, path, "disabled")
    assert config == config_off
    assert all(torch.equal(control[k], v) for k, v in baseline.items())
    for name, model, options, batches in [
        ("standard", "resnet18", {}, 2),
        ("unified", "densenet121-112", {"unified_pseudo_bn": True}, 2),
        ("merged", "resnet18", {"merge_pseudo": True}, 1),
    ]:
        with patch.object(m, "random_sharpness", wraps=m.random_sharpness) as fn:
            _, trained = one_step(m, path, name, model, sharpness_p=1.0, **options)
            assert fn.call_count == batches
            if name == "standard":
                assert any(not torch.equal(trained[k], v) for k, v in baseline.items())
    print(
        "OK: git apply, --help, RNG, unchanged default, CPU R18/DN121, separate/unified/merged pseudo."
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="round2-sharpness-") as tmp:
        smoke(Path(tmp))
