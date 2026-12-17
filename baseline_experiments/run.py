import argparse
import csv
import time
from pathlib import Path

import math
import random
import numpy as np
import pandas as pd
import torch


from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.models import resnet50

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("--size", type=int, default=80)
parser.add_argument("--fold", type=int, choices=range(3), default=0)
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--predict", type=Path, metavar="CHECKPOINT",
                    help="Predict data/test.csv and write submission.csv beside the checkpoint")
parser.add_argument("--evaluate-ensemble", action="store_true")
parser.add_argument("--external", type=Path, help="External labeled training-only manifest relative to data")
parser.add_argument("--reviewed", type=Path, help="Approved crop manifest relative to data")
parser.add_argument("--extra", action="store_true", help="Include mined crops from training bouquets")
parser.add_argument("--compact", action="store_true", help="Train the small-image residual CNN from scratch")
parser.add_argument("--bouquet-crops", action="store_true")
parser.add_argument("--variants", nargs="+", default=[], choices=[
    "color", "multiscale", "intermediate", "hard", "background", "balanced-loss"])
parser.add_argument("--export-logits", type=Path, help="Evaluate a checkpoint on the validation fold")
parser.add_argument("--architecture", choices=["wide", "convnext", "efficientnet", "densenet", "se"])
parser.add_argument("--ema", action="store_true")
parser.add_argument("--low-resolution", action="store_true")
parser.add_argument("--metric", action="store_true")
parser.add_argument("--mix", choices=["mixup", "cutmix"])
parser.add_argument("--export-features", action="store_true")
parser.add_argument("--train-only-fold", type=int, choices=range(3))
parser.add_argument("--fixed-epoch", action="store_true")
parser.add_argument("--batch", type=int, default=24)
parser.add_argument("--steps", type=int, default=32)
parser.add_argument("--gray", action="store_true")
args = parser.parse_args()
if args.external and (args.reviewed or args.extra):
    parser.error("Choose one source of additional training crops")
if args.reviewed:
    args.extra = True
if args.extra and args.fold != 0:
    parser.error("The crop teacher was trained on folds 1 and 2. Use fold 0 for validation.")
if args.compact and (args.gray or args.size % 2):
    parser.error("--compact requires RGB and an even size")
variants = set(args.variants)
if variants and not args.compact:
    parser.error('--variants requires --compact')
if variants and (args.extra or args.external):
    parser.error('--variants uses the original training IDs')
if args.architecture and (args.compact or args.gray):
    parser.error("--architecture is a separate RGB model")
if (args.metric or args.export_features) and (not args.compact or variants):
    parser.error("Embedding experiments use the compact model")
if args.metric and args.mix:
    parser.error("Metric training requires unmixed labels")
data = args.data

SEED = 1043
IMAGE_SIZE, BATCH = args.size, args.batch
EPOCHS, STEPS_PER_EPOCH = args.epochs, args.steps
SAMPLING_POWER = 0.75

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
layout = torch.contiguous_format if device.type == "mps" else torch.channels_last
torch.set_num_threads(min(8, torch.get_num_threads()))
train = pd.read_csv(data / "train.csv")

classes = pd.read_csv(data / "classes.csv").sort_values("Target")
n_classes = len(classes)
fit = train[train.fold != args.fold]
valid = train[train.fold == args.fold]
if args.train_only_fold is not None:
    if args.train_only_fold == args.fold or args.extra or args.external:
        parser.error("--train-only-fold requires a distinct fold and original training data")
    fit = fit[fit.fold == args.train_only_fold]
assert classes.Target.tolist() == list(range(30))
assert set(fit.Target) == set(valid.Target) == set(classes.Target)

padding = 116 if args.gray else (124, 116, 104)
augment = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomAffine(12, translate=(0.07, 0.07), scale=(0.87, 1.12),
                   interpolation=T.InterpolationMode.BILINEAR, fill=padding),
    T.ColorJitter(brightness=0.19, contrast=0.17, saturation=0 if 'color' in variants else 0.21,
                  hue=0 if 'color' in variants else 0.015),
])

center_mask = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
inset = IMAGE_SIZE // 6
ImageDraw.Draw(center_mask).ellipse((inset, inset, IMAGE_SIZE-inset, IMAGE_SIZE-inset), fill=255)
center_mask = center_mask.filter(ImageFilter.GaussianBlur(IMAGE_SIZE / 14))


class Flowers(Dataset):
    def __init__(self, frame, folder, training=False, crops=None):
        self.ids = frame.Id.tolist()
        self.targets = frame.Target.tolist() if "Target" in frame else self.ids
        self.training = training
        self.crops = crops
        self.images = []
        paths = frame.image_path if "image_path" in frame else [Path(folder) / f"{ident}.jpg" for ident in self.ids]
        for path in paths:
            with Image.open(data / path) as img:
                rgb = ImageOps.exif_transpose(img).convert("L" if args.gray else "RGB")
                self.images.append(ImageOps.pad(rgb, (IMAGE_SIZE, IMAGE_SIZE),
                                   method=Image.Resampling.BILINEAR, color=padding))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        image = self.images[i]
        if self.crops is not None and random.random() < 0.5:
            crop = self.crops[i].convert("L" if args.gray else "RGB")
            image = ImageOps.pad(crop, (IMAGE_SIZE, IMAGE_SIZE),
                                 method=Image.Resampling.BILINEAR, color=padding)
        if self.training:
            if "background" in variants and random.random() < 0.5:
                blurred = image.filter(ImageFilter.GaussianBlur(IMAGE_SIZE / 25))
                image = Image.composite(image, blurred, center_mask)
            image = augment(image)
            if args.low_resolution and random.random() < 0.5:
                side = random.randint(max(2, round(IMAGE_SIZE * 0.43)), round(IMAGE_SIZE * 0.86))
                image = image.resize((side, side), Image.Resampling.BILINEAR).resize(
                    (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        return T.functional.pil_to_tensor(image), self.targets[i]



counts = torch.bincount(torch.tensor(fit.Target.to_numpy()), minlength=n_classes)
weights = counts.double().pow(-SAMPLING_POWER)[fit.Target.to_numpy(copy=True)]

def batch_to_device(images):
    return images.to(device=device, dtype=torch.float32,
                     memory_format=layout).div_(127.5).sub_(1.0)
seed_all(SEED)
if args.architecture:
    from next_methods import build_architecture
    model = build_architecture(args.architecture, n_classes)
elif args.compact:
    from compact import compact_model
    model = compact_model(n_classes)
else:
    model = resnet50(weights=None, num_classes=n_classes, zero_init_residual=True)
if args.gray:
    model.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
if variants & {"multiscale", "intermediate"}:
    from flower_views import FlowerViews
    model = FlowerViews(model, "multiscale" in variants, "intermediate" in variants)
model = model.to(device=device, memory_format=layout)
use_amp = device.type == "cuda" and args.architecture is not None
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
ema = None
if args.ema:
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995), use_buffers=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.015, foreach=False)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
total_steps = EPOCHS * STEPS_PER_EPOCH
warmup = min(3 * STEPS_PER_EPOCH, total_steps // 5)

def step_lr(step):
    if step < warmup:
        return 1e-3 * (step + 1) / warmup
    t = (step - warmup) / (total_steps - warmup)
    return 1e-3 * (0.04 + 0.96 * (1 + math.cos(math.pi * t)) / 2)


@torch.inference_mode()
def predict_logits(loader, crop=False, network=None):
    network = model if network is None else network
    network.eval()
    batches = []
    for images, _ in loader:
        inputs = batch_to_device(images)
        if crop:
            from flower_views import center_view
            inputs = center_view(inputs)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = network(inputs)
            if args.compact or args.architecture:
                logits = (logits + network(inputs.flip(-1))) / 2
        logits = logits.float()
        logits = logits.cpu()
        batches.append(logits)
    return torch.cat(batches)

def balanced_accuracy(y, pred):
    return np.mean([np.mean(pred[y == cls] == cls) for cls in np.unique(y)])

valid_y = valid.Target.to_numpy()
adjustment = (1 - SAMPLING_POWER) * counts.float().log()
if "balanced-loss" in variants:
    weights = torch.ones_like(weights)
    adjustment = torch.zeros_like(adjustment)
prior = counts.float().log().to(device)
name = f"{'gray' if args.gray else 'rgb'}_{args.size}_fold{args.fold}_{args.epochs}ep.csv"
if args.compact:
    name = "compact_" + name
if args.extra:
    name = ("reviewed_" if args.reviewed else "expanded_") + name
if args.external:
    name = "external_" + name
if args.bouquet_crops:
    name = "bouquet_" + name
if variants:
    name = "_".join(sorted(variants)) + "_" + name
options = [args.architecture, "ema" if args.ema else None,
           "lowres" if args.low_resolution else None, "metric" if args.metric else None,
           args.mix, "fixed" if args.fixed_epoch else None]
if args.train_only_fold is not None:
    options.append(f"train{args.train_only_fold}")
if args.steps != 32:
    options.append(f"{args.steps}steps")
if args.batch != 24:
    options.append(f"batch{args.batch}")
output = Path(__file__).with_name("_".join([x for x in options if x] + [name]))
if args.predict:
    model.load_state_dict(torch.load(args.predict, map_location=device, weights_only=True))
    test = pd.read_csv(data / "test.csv")
    if not test.Id.is_unique:
        raise ValueError("Duplicate test IDs")
    loader = DataLoader(Flowers(test, "test"), batch_size=2 * BATCH)
    test["Target"] = (predict_logits(loader) - adjustment).argmax(1).numpy()
    test[["Id", "Target"]].to_csv(args.predict.with_name("submission.csv"), index=False)
    raise SystemExit

valid_dl = DataLoader(Flowers(valid, "train"), batch_size=2 * BATCH)
if args.export_logits:
    model.load_state_dict(torch.load(args.export_logits, map_location=device, weights_only=True))
    np.savez_compressed(output.with_suffix(".logits.npz"), ids=valid.Id.to_numpy(dtype=str),
                        targets=valid_y, logits=predict_logits(valid_dl).numpy(),
                        crop_logits=predict_logits(valid_dl, crop=True).numpy(),
                        adjustment=adjustment.numpy())
    if args.export_features:
        model.eval()
        def extract(loader):
            with torch.inference_mode():
                return torch.cat([model[:-1](batch_to_device(images)).cpu()
                                  for images, _ in loader]).numpy()
        train_dl = DataLoader(Flowers(fit, "train"), batch_size=2 * BATCH)
        np.savez_compressed(output.with_suffix(".features.npz"),
                            train=extract(train_dl), labels=fit.Target.to_numpy(),
                            valid=extract(valid_dl), targets=valid_y,
                            ids=valid.Id.to_numpy(dtype=str))
    raise SystemExit
if args.evaluate_ensemble:
    model.load_state_dict(torch.load(data / (output.stem + ".pt"), map_location=device, weights_only=True))
    neural = (predict_logits(valid_dl) - adjustment).softmax(1).numpy()
    texture = pd.read_pickle(data / f"texture_fold{args.fold}.pkl").set_index("Id")
    texture = texture.loc[valid.Id, classes.Target.astype(str)].to_numpy()
    scores = []
    for label, probabilities in [("cnn", neural), ("texture", texture),
                                 ("ensemble_80_20", 0.8 * neural + 0.2 * texture)]:
        scores.append((label, balanced_accuracy(valid_y, probabilities.argmax(1))))
    pd.DataFrame(scores, columns=["method", "balanced_accuracy"]).to_csv(
        output.with_suffix(".ensemble.csv"), index=False)
    raise SystemExit
crops = None
if args.bouquet_crops:
    from bouquet_crop import BouquetCrops
    crops = BouquetCrops(data, fit, valid)
train_images = Flowers(fit, "train", training=True, crops=crops)
if args.extra:
    extra = pd.read_csv(data / (args.reviewed or "mined.csv"))
    reliable = extra.review_approved if args.reviewed else (
        extra.accepted & (extra.confidence >= 0.72) & (extra.similarity >= 0.76)
    )
    extra = extra[(extra.fold != args.fold) & reliable].copy()
    sources = pd.read_csv(data / "train_crop_bouquets.csv").merge(train, on="Id")
    allowed = set(sources.loc[sources.fold != args.fold, "bouquet_id"])
    held_out = set(sources.loc[sources.fold == args.fold, "bouquet_id"])
    assert set(extra.bouquet_id) <= allowed - held_out
    assert extra.Id.is_unique and len(extra) > 0
if args.external:
    extra = pd.read_csv(data / args.external)
    assert extra.Id.is_unique and not set(extra.Id) & set(train.Id)
    assert extra.Target.isin(classes.Target).all()
if args.extra or args.external:
    additional = Flowers(extra, "mined", training=True)
    train_images = torch.utils.data.ConcatDataset([train_images, additional])
    # Cap pseudo-labels at 25% of each class's sampling mass.
    labels = torch.as_tensor(extra.Target.to_numpy(copy=True))
    frequency = torch.bincount(labels, minlength=n_classes)
    relative = torch.clamp((1 / 3) * counts[labels] / frequency[labels], max=1)
    extra_weights = counts[labels].double().pow(-SAMPLING_POWER) * relative
    weights = torch.cat([weights, extra_weights])
    print(f"Original: {len(fit)}, mined: {len(extra)}, validation: {len(valid)}", flush=True)
best_adjusted = -1.0
started = time.monotonic()
with output.open("x", newline="") as stream:
    csv.writer(stream).writerow(["epoch", "loss", "raw_ba", "adjusted_ba", "seconds"])
hardness = torch.zeros_like(weights)
for epoch in range(1, EPOCHS + 1):
    seed_all(SEED + epoch)
    rng = torch.Generator().manual_seed(SEED + epoch)
    sampling = weights
    if "hard" in variants and epoch > EPOCHS * 0.75:
        sampling = weights * (1 + hardness)
    sampler = WeightedRandomSampler(sampling, STEPS_PER_EPOCH * BATCH, generator=rng)
    indices = list(sampler)
    train_dl = DataLoader(train_images, batch_size=BATCH, sampler=indices)
    model.train()
    train_loss = 0.0
    for index, (images, labels) in enumerate(train_dl):
        optimizer.param_groups[0]["lr"] = step_lr((epoch - 1) * STEPS_PER_EPOCH + index)
        optimizer.zero_grad(set_to_none=True)
        labels = labels.to(device)
        inputs = batch_to_device(images)
        if args.mix:
            from next_methods import mix_batch
            inputs, permutation, fraction = mix_batch(inputs, args.mix, random)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            if args.metric:
                from next_methods import contrastive_loss
                embedding = model[:-1](inputs)
                logits = model[-1](embedding)
            else:
                logits = model(inputs)
        if "hard" in variants:
            ids = indices[index * BATCH:(index + 1) * BATCH]
            mistakes = logits.detach().argmax(1).ne(labels).cpu().double()
            hardness[ids] = 0.85 * hardness[ids] + 0.15 * mistakes
        loss = loss_fn(logits + prior if "balanced-loss" in variants else logits, labels)
        if args.metric:
            loss = loss + 0.15 * contrastive_loss(embedding, labels)
        if args.mix:
            loss = fraction * loss + (1 - fraction) * loss_fn(logits, labels[permutation])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=False)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None and scaler.get_scale() >= scale:
            ema.update_parameters(model)
        train_loss += loss.item()
    logits = predict_logits(valid_dl)
    raw = balanced_accuracy(valid_y, logits.argmax(1).numpy())
    adjusted = balanced_accuracy(valid_y, (logits - adjustment).argmax(1).numpy())
    selected = model
    if ema is not None:
        ema_logits = predict_logits(valid_dl, network=ema)
        ema_adjusted = balanced_accuracy(valid_y, (ema_logits - adjustment).argmax(1).numpy())
        ema_log = output.with_suffix(".ema.csv")
        with ema_log.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if epoch == 1:
                writer.writerow(["epoch", "ordinary_ba", "ema_ba"])
            writer.writerow([epoch, adjusted, ema_adjusted])
        adjusted, logits, selected = ema_adjusted, ema_logits, ema.module
    if (args.fixed_epoch and epoch == EPOCHS) or (not args.fixed_epoch and adjusted > best_adjusted):
        best_adjusted = adjusted
        predictions = valid[["Id", "Target"]].copy()
        predictions["prediction"] = (logits - adjustment).argmax(1).numpy()
        predictions.to_csv(output.with_suffix(".predictions.csv"), index=False)
        torch.save(selected.state_dict(), data / (output.stem + ".pt"))
    with output.open("a", newline="") as stream:
        csv.writer(stream).writerow([epoch, train_loss / STEPS_PER_EPOCH, raw, adjusted, round(time.monotonic()-started, 2)])
