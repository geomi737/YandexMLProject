"""Mine additional non-overlapping crops. Labels are predictions, not annotations."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from compact import compact_model

SIZE = 112
columns = ["Id", "bouquet_id", "fold", "Target", "x_min", "y_min", "x_max", "y_max",
           "confidence", "similarity", "accepted"]
coords = columns[4:8]


def distinct(box, previous):
    if not previous:
        return True
    boxes = np.asarray(previous)
    left = np.maximum(boxes[:, :2], box[:2])
    right = np.minimum(boxes[:, 2:], box[2:])
    overlap = np.maximum(0, right - left).prod(1)
    smaller = np.minimum((boxes[:, 2:] - boxes[:, :2]).prod(1),
                         (box[2] - box[0]) * (box[3] - box[1]))
    return bool(np.all(overlap < 0.47 * smaller))


@torch.inference_mode()
def scan(image, references, targets, model, device, previous=(), dense=False):
    encoder = model[:-1]
    reference_images = np.stack([np.asarray(image.crop(box).resize((SIZE, SIZE))) for box in references])
    refs = torch.as_tensor(reference_images, device=device).permute(0, 3, 1, 2).float() / 127.5 - 1
    reference_features = torch.nn.functional.normalize(encoder(refs).float())
    reference_colors = refs[:, :, 24:88, 24:88].mean((2, 3))
    reference_sizes = torch.tensor([((b[2]-b[0])*(b[3]-b[1]))**0.5 for b in references], device=device)
    targets = torch.tensor(targets, device=device)
    allowed = torch.zeros(30, dtype=torch.bool, device=device)
    allowed[targets] = True
    width, height = image.size
    short = min(width, height)
    candidates = []
    fractions = (0.05, 0.065, 0.09, 0.125, 0.18, 0.26, 0.37) if dense else (0.075, 0.11, 0.16, 0.23, 0.33, 0.47)
    stride = 40 if dense else 44
    for fraction in fractions:
        side = round(short * fraction)
        if side < (26 if dense else 38):
            continue
        if not ((side / reference_sizes >= 0.48) & (side / reference_sizes <= 1.85)).any():
            continue
        scale = SIZE / side
        resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
        pixels = torch.from_numpy(np.array(resized)).to(device)
        windows = pixels.unfold(0, SIZE, stride).unfold(1, SIZE, stride)
        positions = [(y, x) for y in range(windows.shape[0]) for x in range(windows.shape[1])]
        for start in range(0, len(positions), 48):
            batch = positions[start:start + 48]
            ys, xs = zip(*batch)
            inputs = windows[list(ys), list(xs)].float() / 127.5 - 1
            detail = inputs[:, :, 22:90, 22:90].std(dim=(2, 3)).mean(1)
            center = inputs[:, :, 20:92:2, 20:92:2]
            edges = (center.diff(dim=2).abs().mean((1, 2, 3)) +
                     center.diff(dim=3).abs().mean((1, 2, 3))) / 2
            detailed = ((detail > 0.11) & (edges > 0.042)).nonzero().flatten()
            if not len(detailed):
                continue
            batch = [batch[i] for i in detailed.tolist()]
            inputs, center = inputs[detailed], center[detailed]
            inputs = inputs.contiguous(memory_format=torch.channels_last)
            features = encoder(inputs)
            logits = model[-1](features).float()
            scores, labels = logits.softmax(1).max(1)
            keep = allowed[labels] & (scores >= 0.17)
            indices = keep.nonzero().flatten()
            if not len(indices):
                continue
            flipped = model(inputs[indices].flip(-1))
            combined = ((logits[indices] + flipped) / 2).softmax(1)
            confidence, target = combined.max(1)
            stable = (target == labels[indices]) & (target == flipped.argmax(1))
            central = torch.nn.functional.interpolate(inputs[indices, :, 18:94, 18:94],
                                                      size=(SIZE, SIZE), mode="bilinear", align_corners=False)
            central_scores = model(central).float().softmax(1).gather(1, target[:, None]).flatten()
            stable &= central_scores >= 0.20
            similarity = torch.nn.functional.normalize(features[indices].float()) @ reference_features.T
            color_gap = (center[indices].mean((2, 3))[:, None] - reference_colors).abs().mean(2)
            ratio = side / reference_sizes
            matches = ((target[:, None] == targets) & (ratio >= 0.48) & (ratio <= 1.85)
                       & (color_gap < 0.56))
            similarity = similarity.masked_fill(~matches, -1).max(1).values
            for i, score, label, agreement, sim, central_score in zip(
                    indices.tolist(), confidence.tolist(), target.tolist(), stable.tolist(),
                    similarity.tolist(), central_scores.tolist()):
                if score < 0.20 or sim < 0.48:
                    continue
                y, x = batch[i]
                x = min(width - side, round(x * stride / scale))
                y = min(height - side, round(y * stride / scale))
                box = (x, y, x + side, y + side)
                accepted = agreement and score >= 0.42 and sim >= 0.64
                candidates.append((accepted, score + sim + 0.6 * central_score, score, sim, label, box))
    occupied = [*references, *previous]
    for accepted, _, score, sim, label, box in sorted(candidates, reverse=True):
        if distinct(box, occupied):
            occupied.append(box)
            yield box, label, score, sim, accepted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    data = args.data
    prefix = "mined_dense" if args.dense else "mined"
    output = data / prefix
    records = data / (prefix + "_metadata")
    previous = {}
    if args.dense:
        existing = pd.read_csv(data / "mined.csv")
        previous = {key: group[coords].values.tolist() for key, group in existing.groupby("bouquet_id")}
    output.mkdir(exist_ok=True)
    records.mkdir(exist_ok=True)
    table = pd.read_csv(data / "train.csv").merge(pd.read_csv(data / "train_crop_bouquets.csv"),
                                                  validate="one_to_one")
    bouquets = pd.read_csv(data / "train_bouquet_composition.csv").set_index("bouquet_id")
    assert table.groupby("bouquet_id").fold.nunique().max() == 1
    assert set(table.bouquet_id) == set(bouquets.index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    model = compact_model(30)
    checkpoint = Path(__file__).with_name("compact_rgb_112_fold0_120ep.pt")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device, memory_format=torch.channels_last).eval()
    if device.type == "cuda":
        model.half()

    print(device, len(bouquets), flush=True)
    paths = []
    for index, (key, group) in enumerate(table.sort_values("fold", ascending=False).groupby("bouquet_id", sort=False)):
        path = records / (key + ".csv")
        paths.append(path)
        if path.exists():
            continue
        meta = bouquets.loc[key]
        with Image.open(data / meta.image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        assert image.size == (meta.width, meta.height), key
        rows = []
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            for box, label, score, sim, accepted in scan(image, group[coords].values.tolist(), group.Target.tolist(), model, device,
                                                      previous.get(key, ()), args.dense):
                ident = f"{key}_{box[0]}_{box[1]}_{box[2]}_{box[3]}"
                image.crop(box).save(output / (ident + ".jpg"), quality=95)
                rows.append([ident, key, int(group.fold.iloc[0]), label, *box, score, sim, accepted])
        temp = path.with_suffix(".tmp")
        pd.DataFrame(rows, columns=columns).to_csv(temp, index=False)
        temp.replace(path)
        if index % 50 == 0:
            print(index + 1, key, len(rows), flush=True)
    result = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    manifest = data / (prefix + ".csv")
    result.to_csv(manifest.with_suffix(".tmp"), index=False)
    manifest.with_suffix(".tmp").replace(manifest)
    print(result.groupby(["fold", "accepted"]).size())


if __name__ == "__main__":
    main()
