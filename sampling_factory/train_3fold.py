"""Train a clean 3-fold multi-seed ensemble (no pseudo-labels, zero fold leakage) using our best ResNet-18 recipe."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "self_training" / "ensemble_3fold_no_pseudo"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("resnet18", "resnet34", "densenet121", "densenet121-112"), default="resnet18")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", type=str, default="0,1,2", help="Comma-separated validation folds (default: 0,1,2)")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated seeds per fold (default: 42,43,44)")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--aux-weights", type=str, default="0.1,0,0")
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--cutmix", type=float, default=1.0)
    parser.add_argument("--mixup-off-last", type=int, default=60)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--val-from", type=int, default=500)
    parser.add_argument("--no-compile", dest="use_compile", action="store_false")
    parser.add_argument("--pseudo-root", type=Path, default=None, help="Directory with fold_0/fold_1/fold_2 pseudo dirs (enables pseudo-labels)")
    parser.add_argument("--pseudo-soft-alpha", type=float, default=0.5, help="Soft distillation weight when --pseudo-root is set")
    args = parser.parse_args()

    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        for seed in seeds:
            run_dir = args.output_dir / f"fold_{fold}_seed_{seed}"
            print(f"\n========== Training fold={fold} seed={seed} -> {run_dir} ==========", flush=True)
            cmd = [
                sys.executable,
                str(ROOT / "train_multitask.py"),
                "--backbone", args.backbone,
                "--head", "parallel",
                "--val-fold", str(fold),
                "--seed", str(seed),
                "--image-size", str(args.image_size),
                "--aux-weights", args.aux_weights,
                "--mixup", str(args.mixup),
                "--cutmix", str(args.cutmix),
                "--mixup-off-last", str(args.mixup_off_last),
                "--label-smoothing", str(args.label_smoothing),
                "--epochs", str(args.epochs),
                "--workers", str(args.workers),
                "--val-from", str(args.val_from),
                *(["--compile"] if args.use_compile else []),
                *(
                    ["--pseudo-dir", str(args.pseudo_root / f"fold_{fold}"), "--pseudo-soft-alpha", str(args.pseudo_soft_alpha)]
                    if args.pseudo_root is not None
                    else ["--no-pseudo"]
                ),
                "--output-dir", str(run_dir),
            ]
            subprocess.run(cmd, check=True)

    sub_path = args.output_dir / "submission_4x_tta.csv"
    print(f"\n========== Evaluating OOF & generating {sub_path} ==========", flush=True)
    eval_cmd = [
        sys.executable,
        str(ROOT / "eval_3fold.py"),
        "--ensemble-dir", str(args.output_dir),
        "--backbone", args.backbone,
        "--image-size", str(args.image_size),
        "--submission", str(sub_path),
    ]
    subprocess.run(eval_cmd, check=True)


if __name__ == "__main__":
    main()
