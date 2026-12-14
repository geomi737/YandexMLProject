"""Evaluate individual 112px ResNet teachers without averaging folds or seeds."""
import argparse
from pathlib import Path

import pandas as pd
import torch

if __package__:
    from .eval_3fold import DATA_DIR, Flowers, load_model, zoom_batch
else:
    from eval_3fold import DATA_DIR, Flowers, load_model, zoom_batch

ROOT = Path(__file__).resolve().parent / "self_training"


def ba(scores, y):
    return 100 * (torch.bincount(y[scores.argmax(1) == y], minlength=30) / torch.bincount(y)).mean().item()


@torch.inference_mode()
def predict(model, x, device):
    outputs = []
    for batch in x.split(48):
        batch = batch.to(device, memory_format=torch.channels_last)
        outputs.append(model(batch).cpu())
    return torch.cat(outputs)


def resize_view(x, size):
    return torch.nn.functional.interpolate(
        x, size=size, mode="bilinear", align_corners=False, antialias=True
    )


def class_bias(train_targets):
    """Residual log prior after sampling with frequency ** -0.75."""
    counts = torch.bincount(torch.as_tensor(train_targets), minlength=30)
    if counts.numel() != 30 or not counts.all():
        raise ValueError("Expected labels for all 30 classes in the training split")
    return counts.float().log() * 0.25


@torch.inference_mode()
def single_probs(model, x, bias=None):
    """112px normalized batch, model in eval mode. Omit bias for pseudo generation."""
    if model.training:
        raise ValueError("Call model.eval() first")
    small = resize_view(x, 96)
    probs = torch.stack([
        model(view).float().softmax(1) for view in (x, x.flip(3), small, small.flip(3))
    ]).mean(0)
    if bias is None:
        return probs
    return (probs.clamp_min(1e-30).log() - bias.to(probs.device)).softmax(1)


@torch.inference_mode()
def recalibrate_bn(model, train_x, seed):
    """Update buffers in memory using unaugmented, labelled train crops only."""
    order = torch.randperm(len(train_x), generator=torch.Generator().manual_seed(seed))
    loader = torch.utils.data.DataLoader(train_x[order], batch_size=48, drop_last=True)
    torch.optim.swa_utils.update_bn(loader, model, device=next(model.parameters()).device)


def views(x, extended):
    yield x
    yield x.flip(3)
    zoom = zoom_batch(x, 1.06)
    yield zoom
    yield zoom.flip(3)
    for size in ((96, 128, 144) if extended else (96,)):
        scaled = resize_view(x, size)
        yield scaled
        yield scaled.flip(3)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="ensemble_3fold_r18_round3")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--extended", action="store_true", help="Also evaluate 128 and 144 px")
    parser.add_argument("--bn", action="store_true", help="Recompute BatchNorm on labelled training images only")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    df = pd.read_csv(DATA_DIR / "train.csv")
    y = torch.tensor(df.Target.to_list())
    images = Flowers(df, DATA_DIR / "train", image_size=112)
    x = torch.stack([im for im, _ in images])
    print(device, args.run, "fold seed epoch raw project4 small4 small4_prior raw_prior train_raw",
          "bn bn_prior" if args.bn else "", "large8" if args.extended else "")
    for fold in range(3):
        val = torch.tensor((df.fold == fold).to_list())
        prior = class_bias(y[~val])
        for seed in args.seeds:
            path = ROOT / args.run / f"fold_{fold}_seed_{seed}" / f"seed_{seed}.pt"
            model, epoch, _ = load_model(path, device)
            model.to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                z = torch.stack([predict(model, v, device) for v in views(x[val], args.extended)]).float()
                train = predict(model, x[~val], device).float()
            if args.cache:
                args.cache.mkdir(parents=True, exist_ok=True)
                torch.save((z, train), args.cache / f"{args.run}_{fold}_{seed}.pt")
            multi = z[[0, 1, 4, 5]].softmax(2).mean(0).log()
            scores = [z[0], z[:4].softmax(2).mean(0), multi, multi - prior, z[0] - prior]
            results = [ba(s, y[val]) for s in scores] + [ba(train, y[~val])]
            if args.bn:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                    recalibrate_bn(model, x[~val], seed)
                    updated = predict(model, x[val], device).float()
                results.extend([ba(updated, y[val]), ba(updated - prior, y[val])])
            if args.extended:
                results.append(ba(z[[0, 1, 4, 5, 6, 7, 8, 9]].mean(0), y[val]))
            print(fold, seed, epoch, *(f"{v:.2f}" for v in results), flush=True)


if __name__ == "__main__":
    main()
