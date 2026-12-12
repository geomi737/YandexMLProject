"""Fine-tune a compact bilinear classifier from a checkpoint trained on the same split."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.special import softmax
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.transforms.functional import pil_to_tensor

from .flower_covariance import encoder
from .flower_sweep import OUT, PADDING, D, frames, save
from .sweep_report import report

WORK = Path("baseline_experiments/flower_bilinear")


class Crops(Dataset):
    def __init__(self, frame, folder, train, size=112):
        self.size = size
        self.targets = frame.Target.to_numpy()
        self.images = []
        for name in frame.Id:
            with Image.open(D / folder / (name + ".jpg")) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                rgb.thumbnail((176, 176))
                self.images.append(rgb)
        self.train = train
        self.augment = T.Compose(
            [
                T.RandomHorizontalFlip(),
                T.RandomAffine(
                    25,
                    translate=(0.08, 0.08),
                    scale=(0.82, 1.18),
                    interpolation=T.InterpolationMode.BILINEAR,
                    fill=PADDING,
                ),
                T.ColorJitter(0.15, 0.16, 0.18, 0.025),
            ]
        )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        image = self.images[i]
        # Randomize the amount of padding while keeping every original pixel in view.
        w, h = image.size
        exponent = float(torch.rand(())) if self.train else 0.5
        sides = [max(1, round(self.size * (v / max(w, h)) ** exponent)) for v in (w, h)]
        image = ImageOps.pad(
            image.resize(sides, Image.Resampling.BILINEAR),
            (self.size, self.size),
            Image.Resampling.BILINEAR,
            color=PADDING,
        )
        if self.train:
            image = self.augment(image)
        return pil_to_tensor(image).float() / 127.5 - 1, int(self.targets[i])


class Bilinear(nn.Module):
    def __init__(self, backbone, wide):
        super().__init__()
        self.backbone = backbone
        self.wide = wide
        channels = (96, 192, 384) if wide else (128, 256, 512)
        self.projections = nn.ModuleList(
            nn.Conv2d(c, 40, 1, bias=False) for c in channels
        )
        self.readout = nn.Linear(3 * 820, 30)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        indices = torch.triu_indices(40, 40)
        self.register_buffer("rows", indices[0])
        self.register_buffer("cols", indices[1])

    def forward(self, x):
        m = self.backbone
        if self.wide:
            blocks = m.features
            x = blocks[:5](x)
            middle = blocks[5:7](x)
            late = blocks[7:9](middle)
        else:
            x = m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))
            middle = m.layer3(x)
            late = m.layer4(middle)
        logits = m.fc(late.mean((2, 3)))
        descriptors = []
        for proj, block in zip(self.projections, (x, middle, late)):
            feats = proj(block).float().flatten(2)
            centered = feats - feats.mean(2, keepdim=True)
            with torch.autocast("cuda", enabled=False):
                cov = (centered @ centered.transpose(1, 2)) / feats.shape[2]
                tri = cov[:, self.rows, self.cols]
                # Smooth signed square root with finite derivative at zero.
                norm = F.normalize(tri / torch.sqrt(tri.abs() + 1e-4))
                descriptors.append(norm)
        return logits.float() + self.readout(12 * torch.cat(descriptors, 1)).float()


@torch.inference_mode()
def predict(model, loaders):
    model.eval()
    blocks = []
    for loader in loaders:
        for x, _ in loader:
            x = x.cuda(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.bfloat16):
                blocks.append(
                    torch.stack(
                        [
                            model(v).float()
                            for v in (
                                x,
                                x.flip(3),
                                x.rot90(1, (2, 3)),
                                x.rot90(3, (2, 3)),
                            )
                        ],
                        1,
                    )
                    .cpu()
                    .numpy()
                )
    return np.concatenate(blocks)


def run(fold, arch):
    torch.manual_seed(73)
    torch.set_num_threads(3)
    tr, v, t = frames(fold)
    name = arch if fold == 0 else f"wide_f{fold}"
    backbone, _ = encoder(name, fold)
    model = Bilinear(backbone, fold != 0).cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 0.000045},
            {"params": model.projections.parameters(), "lr": 0.0004},
            {"params": model.readout.parameters(), "lr": 0.0008},
        ],
        weight_decay=0.04,
        fused=True,
    )
    total = 24 * 32
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    target = tr.Target.to_numpy()
    groups = tr.groupby(["Target", "dataset_tag"]).Id.transform("count").to_numpy()
    weights = (np.bincount(target)[target] ** -0.45) * (groups**-0.45)
    ds = Crops(tr, "train", True)
    dl = DataLoader(
        ds,
        batch_size=24,
        sampler=WeightedRandomSampler(weights, 24 * 32, replacement=True),
    )
    loaders = [
        DataLoader(Crops(frame, folder, False), batch_size=32)
        for frame, folder in [(v, "train"), (t, "kaggle_test")]
    ]
    folder = WORK / name
    folder.mkdir(parents=True, exist_ok=True)
    ref = OUT / ("final" if fold == 0 else name + "_scales")
    with np.load(ref / "predictions.npz") as data:
        base = data["half_se800_prior_only" if fold == 0 else "control"]
    assert np.array_equal(pd.read_csv(ref / "validation.csv").Id, v.Id)
    assert np.array_equal(pd.read_csv(ref / "submission_local.csv").Id, t.Id)
    scores = {"control": base}
    prior = np.log(np.bincount(target))
    for epoch in range(1, 25):
        model.train()
        for x, y in dl:
            opt.zero_grad(set_to_none=True)
            x = x.cuda(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(model(x), y.cuda(), label_smoothing=0.08)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 3.0, error_if_nonfinite=True
            )
            opt.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(model.parameters()), 0.025
                )
                for a, b in zip(ema.buffers(), model.buffers()):
                    if a.is_floating_point():
                        a.lerp_(b, 0.025)
                    else:
                        a.copy_(b)
        if epoch in (6, 12, 24):
            z = predict(ema, loaders)
            save(
                {"model": ema.state_dict(), "fold": fold, "arch": name, "epoch": epoch},
                folder / f"epoch_{epoch}.pt",
            )
            for power in (0.25, 0.75):
                key = f"e{epoch}_{power}"
                p = softmax(z.mean(1) - power * prior, axis=1)
                scores[key] = p
                scores["mix_" + key] = 0.5 * (base + p)
            print(name, epoch, flush=True)
    report(folder, fold, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int)
    parser.add_argument("--arch", default="parallel", choices=["parallel", "se800"])
    args = parser.parse_args()
    run(args.fold, args.arch)
