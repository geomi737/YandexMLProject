"""Sequential GPU queue. Run from repository root after preparing pseudo candidates."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("baseline_experiments/sweep_v2")
WARM = [
    "control112",
    "soft1",
    "soft2",
    "se",
    "detail",
    "linear",
    "arc",
    "supcon",
    "hard",
    "rotate",
]
COLD = ["scratch_base", "scratch_se", "wide", "convnext", "simclr", "byol", "dino"]
SSL = ["simclr", "byol", "dino"]


def jobs():
    yield "retrieval", "sweep_eval", "retrieval parallel --features parallel"
    yield (
        "resize_report",
        "sweep_eval",
        "resize_report resize160 resize192 --group resize160_best,resize192_best",
    )
    for name in WARM:
        flags = ""
        if name == "soft2":
            yield "relabel", "sweep_pseudo", "second"
        if name.startswith("soft"):
            flags = f"--pseudo {name}.csv"
        if name in ["se", "detail", "linear"]:
            flags = f"--arch {name}"
        if name in ["arc", "supcon", "hard"]:
            flags = f"--metric {name}"
        if name == "rotate":
            flags = "--angle 30 --mix"
        yield name, "flower_sweep", f"{name} --epochs 30 {flags}"
    group = "control112_best,soft1_best,soft2_best,se_best,detail_best,linear_best,arc_best,supcon_best,hard_best,rotate_best"
    yield (
        "warm_report",
        "sweep_eval",
        "warm_report parallel resize160 resize192 "
        + " ".join(WARM)
        + " --features parallel --group "
        + group
        + " --group arc_best,supcon_best,hard_best --group soft1_best,soft2_best --group se_best,detail_best,linear_best",
    )
    for name in COLD:
        start = "scratch"
        if name in SSL:
            yield "pre_" + name, "sweep_ssl", name
            start = "pre_" + name
        arch = "wide" if name in SSL else name.removeprefix("scratch_")
        yield (
            name,
            "flower_sweep",
            f"{name} --arch {arch} --start {start} --epochs 60 --steps 32 --batch 24 --lr 0.001 --mix",
        )
    yield (
        "cold_report",
        "sweep_eval",
        "cold_report "
        + " ".join(COLD)
        + " --group wide_best,convnext_best --group scratch_base_best,scratch_se_best,wide_best,convnext_best",
    )
    for fold in (0, 1, 2):
        name = "wide" if fold == 0 else f"wide_f{fold}"
        if fold:
            yield (
                name,
                "flower_sweep",
                f"{name} --arch wide --start scratch --fold {fold} --epochs 60 --steps 32 --batch 24 --lr 0.001 --mix",
            )
        yield (
            f"fold{fold}",
            "sweep_eval",
            f"fold{fold} {name}:ema --features {name}:ema --fold {fold}",
        )
        yield f"locked{fold}", "sweep_scales", f"{name} --fold {fold}"
    yield (
        "linear800",
        "train_multitask",
        f"--data-dir flower-atlas-train --workers 0 --multitask --head linear --aux-weights 0.1,0.03,0.03 --mixup 0.4 --cutmix 1.0 --mixup-off-last 60 --label-smoothing 0.1 --epochs 800 --output-dir {OUT}/linear800",
    )
    yield "linear800_scales", "sweep_scales", "linear800 --team --kinds best last"
    yield "supcon_scales", "sweep_scales", "supcon --kinds best ema"
    yield (
        "se800",
        "train_multitask",
        f"--data-dir flower-atlas-train --workers 0 --se --head parallel --aux-weights 0,0,0 --mixup 0.4 --cutmix 1.0 --mixup-off-last 60 --label-smoothing 0.1 --epochs 800 --output-dir {OUT}/se800",
    )
    yield "se800_scales", "sweep_scales", "se800 --team --kinds best last"
    yield "final", "sweep_final", ""


def run(only):
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, module, args in jobs():
        if only and name not in only:
            continue
        marker = OUT / (name + ".done")
        if marker.exists():
            continue
        cmd = [sys.executable, "-u", "-m", "sampling_factory." + module, *args.split()]
        print(time.ctime(), name, flush=True)
        with (OUT / (name + ".log")).open("a", encoding="utf-8") as log:
            code = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        if code:
            failed.append(name)
            print("FAILED", name, code, flush=True)
        else:
            marker.write_text(" ".join(cmd))
    if failed:
        raise SystemExit("Failed jobs " + str(failed))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("only", nargs="*")
    run(p.parse_args().only)
