"""Evaluate a multi-fold / multi-seed ensemble (OOF Balanced Accuracy) and generate a deterministic Kaggle submission."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ansamble_experiment.experiment import Flowers
from sampling_factory.train_multitask import DATA_DIR, MultiTaskResNet18, compute_metrics


def zoom_batch(x: torch.Tensor, scale: float) -> torch.Tensor:
    _, _, h, w = x.shape
    nh, nw = int(round(h * scale)), int(round(w * scale))
    z = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    if scale > 1.0:
        top = (nh - h) // 2
        left = (nw - w) // 2
        return z[:, :, top : top + h, left : left + w]
    pad_t = (h - nh) // 2
    pad_b = h - nh - pad_t
    pad_l = (w - nw) // 2
    pad_r = w - nw - pad_l
    return F.pad(z, (pad_l, pad_r, pad_t, pad_b), mode="replicate")


@torch.no_grad()
def predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device, *, tta_4x: bool = True) -> torch.Tensor:
    model.eval()
    all_probs = []
    for x, _ in loader:
        x = x.to(device=device, dtype=torch.float32)
        if tta_4x:
            z106 = zoom_batch(x, 1.06)
            views = (x, torch.flip(x, dims=[3]), z106, torch.flip(z106, dims=[3]))
            probs = sum(F.softmax(model(v), dim=1) for v in views) / 4.0
        else:
            probs = F.softmax(model(x), dim=1)
        all_probs.append(probs.cpu())
    return torch.cat(all_probs, dim=0)


def load_model(ckpt_path: Path, device: torch.device, *, backbone: str = "resnet18", head_mode: str = "parallel"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MultiTaskResNet18(
        30,
        {"object_type": 6, "arrangement_type": 2, "difficulty": 3},
        seed=42,
        head_mode=head_mode,
        backbone_name=backbone,
    )
    model.load_state_dict(ckpt["best"]["model_state_dict"])
    model.to(device=device, dtype=torch.float32).eval()
    return model, ckpt["best"]["epoch"], ckpt["best"]["score"]


def discover_checkpoints(ensemble_dir: Path) -> dict[int, list[Path]]:
    by_fold: dict[int, list[Path]] = {}
    for fold_dir in sorted(ensemble_dir.glob("fold_*")):
        if not fold_dir.is_dir():
            continue
        fold_str = fold_dir.name.split("_")[1]
        if not fold_str.isdigit():
            continue
        fold = int(fold_str)
        for ckpt in sorted(fold_dir.glob("seed_*.pt")):
            by_fold.setdefault(fold, []).append(ckpt)
    return by_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble-dir", type=Path, required=True, help="Directory with fold_<k>_seed_<s>/seed_<s>.pt")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--backbone", choices=("resnet18", "resnet34", "densenet121", "densenet121-112", "convnext-112", "cct-112", "looped-cct-112", "looped-cct-sandwich", "looped-cct-dhvt", "resnet18-ms-attn", "se-densenet121-112"), default="resnet18")
    parser.add_argument("--head", choices=("parallel", "residual-mlp", "mlp"), default="parallel")
    parser.add_argument("--no-tta", dest="tta_4x", action="store_false")
    parser.add_argument("--submission", type=Path, default=None, help="Output path for Kaggle submission.csv")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_fold = discover_checkpoints(args.ensemble_dir)
    if not by_fold:
        raise SystemExit(f"No fold_*/seed_*.pt checkpoints found in {args.ensemble_dir}")

    train_df = pd.read_csv(args.data_dir / "train.csv")
    test_df = pd.read_csv(args.data_dir / "test.csv")
    test_df["Target"] = 0  # dummy target for Flowers dataset
    test_loader = DataLoader(
        Flowers(test_df, args.data_dir / "test", image_size=args.image_size),
        batch_size=128,
        shuffle=False,
    )

    oof_probs_list = []
    oof_targets_list = []
    test_probs_sum = None
    total_models = 0

    for fold, ckpts in sorted(by_fold.items()):
        val_df = train_df[train_df.fold == fold].reset_index(drop=True)
        val_loader = DataLoader(
            Flowers(val_df, args.data_dir / "train", image_size=args.image_size),
            batch_size=128,
            shuffle=False,
        )
        fold_probs_sum = None
        for ckpt_path in ckpts:
            model, best_ep, best_ba = load_model(ckpt_path, device, backbone=args.backbone, head_mode=args.head)
            p_val = predict_probs(model, val_loader, device, tta_4x=args.tta_4x)
            fold_probs_sum = p_val if fold_probs_sum is None else (fold_probs_sum + p_val)

            if args.submission is not None:
                p_test = predict_probs(model, test_loader, device, tta_4x=args.tta_4x)
                test_probs_sum = p_test if test_probs_sum is None else (test_probs_sum + p_test)

            m_single = compute_metrics(
                p_val.argmax(dim=1),
                torch.tensor(val_df.Target.tolist(), dtype=torch.long),
                F.nll_loss(torch.log(p_val.clamp(min=1e-12)), torch.tensor(val_df.Target.tolist(), dtype=torch.long)).item(),
                30,
            )
            print(
                f"fold {fold} · {ckpt_path.parent.name}/{ckpt_path.name} (ep {best_ep}, raw {best_ba:.2%}) · "
                f"{'4x TTA' if args.tta_4x else '1x'} BA {m_single['Recall macro']:.2%} · Loss {m_single['Loss']:.4f}",
                flush=True,
            )
            total_models += 1

        fold_probs = fold_probs_sum / len(ckpts)
        fold_targets = torch.tensor(val_df.Target.tolist(), dtype=torch.long)
        fold_loss = F.nll_loss(torch.log(fold_probs.clamp(min=1e-12)), fold_targets).item()
        m_fold = compute_metrics(fold_probs.argmax(dim=1), fold_targets, fold_loss, 30)
        print(
            f"==> Fold {fold} ensemble ({len(ckpts)} models): BA {m_fold['Recall macro']:.2%} · "
            f"Acc {m_fold['Accuracy']:.2%} · Loss {m_fold['Loss']:.4f}\n",
            flush=True,
        )
        oof_probs_list.append(fold_probs)
        oof_targets_list.append(fold_targets)

    oof_probs = torch.cat(oof_probs_list, dim=0)
    oof_targets = torch.cat(oof_targets_list, dim=0)
    oof_loss = F.nll_loss(torch.log(oof_probs.clamp(min=1e-12)), oof_targets).item()
    m_oof = compute_metrics(oof_probs.argmax(dim=1), oof_targets, oof_loss, 30)
    print(
        f"=== OOF TOTAL ({len(by_fold)} folds, {total_models} models, {len(oof_targets)} samples, "
        f"{'4x TTA' if args.tta_4x else '1x'}) ===\n"
        f"OOF Balanced Accuracy: {m_oof['Recall macro']:.2%} · Acc: {m_oof['Accuracy']:.2%} · Loss: {m_oof['Loss']:.4f}",
        flush=True,
    )

    if args.submission is not None and test_probs_sum is not None:
        test_probs = test_probs_sum / total_models
        preds = test_probs.argmax(dim=1).numpy()
        sub = pd.DataFrame({"Id": test_df["Id"], "Target": preds})
        args.submission.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(args.submission, index=False)
        print(f"Saved submission ({len(sub)} rows, {sub['Target'].nunique()}/30 unique classes) to {args.submission}", flush=True)


if __name__ == "__main__":
    main()
