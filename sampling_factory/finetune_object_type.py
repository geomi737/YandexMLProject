"""Fine-tune the built-in aux_heads['object_type'] inside existing Round 2 checkpoints
without adding external models, and evaluate Priority Rate OOF gain before vs after.

Modes:
  - Default (--freeze-backbone): freezes backbone & 30-class fc (BN in eval mode),
    retrains ONLY aux_heads['object_type'] on augmented train crops (~15-20s/model).
  - --unfreeze: lightly fine-tunes backbone + both heads jointly.
"""

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2 as T

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ansamble_experiment.experiment import PADDING, Flowers
from sampling_factory.eval_3fold import discover_checkpoints, load_model, zoom_batch
from sampling_factory.train_multitask import (
    ATTR_COLUMNS,
    DATA_DIR,
    FlowersWithAttributes,
    compute_metrics,
)


@torch.no_grad()
def eval_model_4x(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    cls_probs, aux_probs = [], []
    for x, _ in loader:
        x = x.to(device=device, dtype=torch.float32)
        z106 = zoom_batch(x, 1.06)
        views = (x, torch.flip(x, dims=[3]), z106, torch.flip(z106, dims=[3]))
        p_c, p_a = None, None
        for v in views:
            c_log, a_dict = model(v, return_aux=True)
            pc = F.softmax(c_log, dim=1)
            pa = F.softmax(a_dict["object_type"], dim=1)
            p_c = pc if p_c is None else (p_c + pc)
            p_a = pa if p_a is None else (p_a + pa)
        cls_probs.append((p_c / 4.0).cpu())
        aux_probs.append((p_a / 4.0).cpu())
    return torch.cat(cls_probs, dim=0), torch.cat(aux_probs, dim=0)


def ot_metrics(p_aux: torch.Tensor, y_ot: torch.Tensor, num_ot: int = 6):
    pred = p_aux.argmax(dim=1)
    acc = (pred == y_ot).float().mean().item()
    recs, precs = [], []
    for i in range(num_ot):
        mt = y_ot == i
        mp = pred == i
        tp = (mt & mp).sum().item()
        recs.append(tp / max(1, mt.sum().item()))
        precs.append(tp / max(1, mp.sum().item()))
    bract_rec, bract_prec = recs[0], precs[0]
    return acc, sum(recs) / num_ot, sum(precs) / num_ot, bract_rec, bract_prec


def finetune_one(
    ckpt_path: Path,
    backbone: str,
    train_ds: FlowersWithAttributes,
    val_loader: DataLoader,
    y_ot_val: torch.Tensor,
    class_weights: torch.Tensor,
    device: torch.device,
    *,
    freeze_backbone: bool,
    epochs: int,
    lr: float,
    wd: float,
    aux_weight: float,
    label_smoothing: float,
    reset_head: bool,
    save_path: Path,
):
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, _, _ = load_model(ckpt_path, device, backbone=backbone, head_mode="parallel")

    # Baseline before fine-tuning
    _, aux_before = eval_model_4x(model, val_loader, device)
    b_acc, b_ba, b_mp, b_br, b_bp = ot_metrics(aux_before, y_ot_val)

    if reset_head:
        torch.nn.init.kaiming_normal_(model.aux_heads["object_type"].weight, nonlinearity="linear")
        torch.nn.init.zeros_(model.aux_heads["object_type"].bias)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.aux_heads["object_type"].parameters():
            p.requires_grad = True
        params = list(model.aux_heads["object_type"].parameters())
    else:
        for p in model.parameters():
            p.requires_grad = True
        params = [p for p in model.parameters() if p.requires_grad]

    loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    cw = class_weights.to(device)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        if freeze_backbone:
            model.eval()  # keep BN running stats 100% untouched!
            model.aux_heads["object_type"].train()
        else:
            model.train()

        for x, y_cls, attrs in loader:
            x = x.to(device, non_blocking=True)
            y_cls = y_cls.to(device, non_blocking=True)
            y_ot = attrs[:, 0].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if freeze_backbone:
                    with torch.no_grad():
                        feat = model.extract_features(x)
                    ot_logits = model.aux_heads["object_type"](feat)
                    loss = F.cross_entropy(ot_logits, y_ot, weight=cw, label_smoothing=label_smoothing)
                else:
                    cls_logits, a_dict = model(x, return_aux=True)
                    loss_cls = F.cross_entropy(cls_logits, y_cls, label_smoothing=0.1)
                    loss_ot = F.cross_entropy(a_dict["object_type"], y_ot, weight=cw, label_smoothing=label_smoothing)
                    loss = loss_cls + aux_weight * loss_ot
            loss.backward()
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            _, aux_val = eval_model_4x(model, val_loader, device)
            acc, ba, mp, br, bp = ot_metrics(aux_val, y_ot_val)
            # Track harmonic balance of Macro Precision and Balanced Acc (F-like score)
            score = 2 * mp * ba / max(1e-8, mp + ba)
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    cls_after, aux_after = eval_model_4x(model, val_loader, device)
    a_acc, a_ba, a_mp, a_br, a_bp = ot_metrics(aux_after, y_ot_val)

    print(
        f"  {backbone:15s} {ckpt_path.parent.name}/{ckpt_path.name} | "
        f"OT Acc {b_acc:.2%}->{a_acc:.2%} · BA {b_ba:.2%}->{a_ba:.2%} · "
        f"MPrec {b_mp:.2%}->{a_mp:.2%} · bract R/P {b_br:.1%}/{b_bp:.1%}->{a_br:.1%}/{a_bp:.1%}",
        flush=True,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    new_ckpt = copy.deepcopy(raw_ckpt)
    new_ckpt["best"]["model_state_dict"] = {k: v.cpu() for k, v in best_state.items()}
    torch.save(new_ckpt, save_path)
    return cls_after, aux_before, aux_after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r18-dir", type=Path, default=PROJECT_ROOT / "sampling_factory/self_training/ensemble_3fold_round2")
    parser.add_argument("--dn-dir", type=Path, default=PROJECT_ROOT / "sampling_factory/self_training/ensemble_3fold_densenet121_112_round2")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "sampling_factory/self_training/r2_ot_finetuned_frozen")
    parser.add_argument("--folds", type=str, default="0", help="Comma-separated folds, e.g. '0' or '0,1,2'")
    parser.add_argument("--unfreeze", action="store_true", help="Unfreeze backbone + fc (Variant 2); default freezes them (Variant 1)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--balance-power", type=float, default=0.35, help="Class weight = (1/count)^power (0=uniform, 0.35=gentle, 1.0=full)")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--aux-weight", type=float, default=0.5, help="Only used with --unfreeze")
    parser.add_argument("--reset-head", action="store_true", help="Re-initialize aux_heads['object_type'] from scratch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    freeze_backbone = not args.unfreeze

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    attr_df = pd.read_csv(DATA_DIR / "train_attributes.csv")
    merged = train_df.merge(attr_df, on="Id", how="inner")

    attr_maps = {}
    for col in ATTR_COLUMNS:
        vals = sorted(merged[col].dropna().unique().tolist())
        attr_maps[col] = {v: i for i, v in enumerate(vals)}
    ot_names = sorted(merged["object_type"].dropna().unique().tolist())

    augmentation = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomAffine(12, translate=(0.07, 0.07), scale=(0.87, 1.12), interpolation=T.InterpolationMode.BILINEAR, fill=PADDING),
        T.ColorJitter(brightness=0.19, contrast=0.17, saturation=0.21, hue=0.015),
    ])

    r18_ckpts = discover_checkpoints(args.r18_dir)
    dn_ckpts = discover_checkpoints(args.dn_dir)

    print(
        f"Mode: {'FROZEN backbone (Variant 1)' if freeze_backbone else 'UNFROZEN joint (Variant 2)'} | "
        f"folds={folds} | epochs={args.epochs} | lr={args.lr} | balance_power={args.balance_power}",
        flush=True,
    )

    oof_cls, oof_aux_before, oof_aux_after, oof_y_cls, oof_y_ot = [], [], [], [], []
    fold_slices, fold_counts, mem_masks = [], {}, {}
    offset = 0

    for fold in folds:
        print(f"\n=== FOLD {fold} ===", flush=True)
        fit_df = merged[merged.fold != fold].reset_index(drop=True)
        val_df = merged[merged.fold == fold].reset_index(drop=True)
        train_ds = FlowersWithAttributes(fit_df, DATA_DIR / "train", attr_maps, augmentation, image_size=112)
        val_loader = DataLoader(Flowers(val_df, DATA_DIR / "train", image_size=112), batch_size=128, shuffle=False)

        y_ot_trn = torch.tensor([attr_maps["object_type"][v] for v in fit_df["object_type"]], dtype=torch.long)
        y_ot_val = torch.tensor([attr_maps["object_type"][v] for v in val_df["object_type"]], dtype=torch.long)
        y_cls_val = torch.tensor(val_df["Target"].tolist(), dtype=torch.long)

        ot_counts = torch.bincount(y_ot_trn, minlength=len(ot_names)).float().clamp(min=1.0)
        cw = (1.0 / ot_counts).pow(args.balance_power)
        cw = cw / cw.mean()

        fold_counts[fold] = torch.bincount(torch.tensor(fit_df["Target"].tolist(), dtype=torch.long), minlength=30).float()
        mat = torch.zeros(30, len(ot_names))
        for c, t in zip(fit_df["Target"].tolist(), y_ot_trn.tolist()):
            mat[c, t] += 1.0
        mem_masks[fold] = (mat / mat.sum(dim=1, keepdim=True).clamp(min=1.0)) >= 0.05

        r18_c, r18_ab, r18_aa = [], [], []
        for ckpt in r18_ckpts[fold]:
            sp = args.output_dir / "r18" / ckpt.parent.name / ckpt.name
            ca, ab, aa = finetune_one(
                ckpt, "resnet18", train_ds, val_loader, y_ot_val, cw, device,
                freeze_backbone=freeze_backbone, epochs=args.epochs, lr=args.lr, wd=args.wd,
                aux_weight=args.aux_weight, label_smoothing=args.label_smoothing, reset_head=args.reset_head,
                save_path=sp,
            )
            r18_c.append(ca); r18_ab.append(ab); r18_aa.append(aa)

        dn_c, dn_ab, dn_aa = [], [], []
        for ckpt in dn_ckpts[fold]:
            sp = args.output_dir / "dn121" / ckpt.parent.name / ckpt.name
            ca, ab, aa = finetune_one(
                ckpt, "densenet121-112", train_ds, val_loader, y_ot_val, cw, device,
                freeze_backbone=freeze_backbone, epochs=args.epochs, lr=args.lr, wd=args.wd,
                aux_weight=args.aux_weight, label_smoothing=args.label_smoothing, reset_head=args.reset_head,
                save_path=sp,
            )
            dn_c.append(ca); dn_ab.append(ab); dn_aa.append(aa)

        f_cls = 0.5 * (sum(r18_c) / len(r18_c)) + 0.5 * (sum(dn_c) / len(dn_c))
        f_ab = 0.5 * (sum(r18_ab) / len(r18_ab)) + 0.5 * (sum(dn_ab) / len(dn_ab))
        f_aa = 0.5 * (sum(r18_aa) / len(r18_aa)) + 0.5 * (sum(dn_aa) / len(dn_aa))

        oof_cls.append(f_cls); oof_aux_before.append(f_ab); oof_aux_after.append(f_aa)
        oof_y_cls.append(y_cls_val); oof_y_ot.append(y_ot_val)
        fold_slices.append((fold, offset, offset + len(y_cls_val)))
        offset += len(y_cls_val)

    p_cls = torch.cat(oof_cls)
    p_ab = torch.cat(oof_aux_before)
    p_aa = torch.cat(oof_aux_after)
    y_cls = torch.cat(oof_y_cls)
    y_ot = torch.cat(oof_y_ot)

    b_acc, b_ba, b_mp, b_br, b_bp = ot_metrics(p_ab, y_ot)
    a_acc, a_ba, a_mp, a_br, a_bp = ot_metrics(p_aa, y_ot)
    print(f"\n=== ENSEMBLE OBJECT_TYPE SUMMARY (folds={folds}) ===")
    print(f"  BEFORE: Acc {b_acc:.2%} | BA {b_ba:.2%} | MacroPrec {b_mp:.2%} | bract R/P {b_br:.1%}/{b_bp:.1%}")
    print(f"  AFTER : Acc {a_acc:.2%} | BA {a_ba:.2%} | MacroPrec {a_mp:.2%} | bract R/P {a_br:.1%}/{a_bp:.1%}")

    print(f"\n=== 30-CLASS + CONF-WEIGHTED PRIORITY RATE (s=3.0) ===")
    for tag, p_aux_cur in [("Baseline (no priority)", None), ("Priority BEFORE (alpha=0.5)", p_ab), ("Priority AFTER  (alpha=0.5)", p_aa), ("Priority AFTER  (alpha=0.8)", p_aa)]:
        alpha = 0.8 if "0.8" in tag else 0.5
        out_p, preds3 = [], []
        for fold, st, en in fold_slices:
            pc = p_cls[st:en]
            if p_aux_cur is not None:
                conf, t_hat = p_aux_cur[st:en].max(dim=1)
                boost = 1.0 + alpha * conf.unsqueeze(1) * mem_masks[fold][:, t_hat].T.float()
                pc = pc * boost
                pc = pc / pc.sum(dim=1, keepdim=True)
            out_p.append(pc)
            lp = torch.log(pc.clamp(min=1e-12)) - 3.0 * 0.25 * torch.log(fold_counts[fold].clamp(min=1.0))
            preds3.append(lp.argmax(dim=1))
        pm = torch.cat(out_p)
        loss = F.nll_loss(torch.log(pm.clamp(min=1e-12)), y_cls).item()
        ba0 = compute_metrics(pm.argmax(dim=1), y_cls, loss, 30)["Recall macro"]
        ba3 = compute_metrics(torch.cat(preds3), y_cls, loss, 30)["Recall macro"]
        print(f"  {tag:30s} | Loss {loss:.4f} | s=0: {ba0:.2%} | s=3.0: {ba3:.2%}")


if __name__ == "__main__":
    main()
