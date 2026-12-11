"""Small two-view self-supervision trials, using only training-fold pixels."""

import argparse
import copy
import time

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision.transforms import v2 as T

from .flower_sweep import OUT, D, build, cuda, frames, save


class Pairs(Dataset):
    def __init__(self):
        tr, _, _ = frames()
        df = pd.read_csv(OUT / "candidates.csv")
        assert df.fold.isin([1, 2]).all()
        self.paths = [D / "train" / (i + ".jpg") for i in tr.Id] + [
            OUT / "pseudo_images" / (i + ".jpg") for i in df.Id
        ]
        self.transform = T.Compose(
            [
                T.RandomResizedCrop(80, scale=(0.55, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.3, 0.3, 0.25, 0.03)], p=0.8),
                T.RandomGrayscale(0.08),
                T.ToImage(),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as image:
            x = image.convert("RGB")
            return self.transform(x), self.transform(x)


class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = build("wide")
        self.project = nn.Sequential(
            nn.Linear(384, 384), nn.BatchNorm1d(384), nn.ReLU(), nn.Linear(384, 128)
        )

    def forward(self, x):
        return self.project(self.encoder.features(x)).float()


def objective(method, z, target, center, predict):
    n = len(z) // 2
    if method == "simclr":
        q = F.normalize(z)
        sim = (q @ q.T) / 0.2
        sim = sim.masked_fill(
            torch.eye(len(z), device=z.device, dtype=torch.bool), -1e5
        )
        return F.cross_entropy(sim, torch.arange(len(z), device=z.device).roll(n))
    if method == "byol":
        return 2 - 2 * F.cosine_similarity(predict(z), target.roll(n, 0)).mean()
    q = (z / 0.15).log_softmax(1)
    prob = ((target - center) / 0.07).softmax(1)
    center.lerp_(target.mean(0), 0.1)
    return -(q * prob.roll(n, 0)).sum(1).mean()


def run(method, epochs, steps):
    torch.manual_seed(137)
    torch.set_num_threads(3)
    out = OUT / ("pre_" + method)
    out.mkdir(exist_ok=True)
    data = Pairs()
    loader = DataLoader(
        data,
        batch_size=24,
        sampler=RandomSampler(data, replacement=True, num_samples=24 * steps),
    )
    student = Project().to("cuda", memory_format=torch.channels_last)
    target = copy.deepcopy(student).requires_grad_(False)
    predict = nn.Sequential(
        nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 128)
    ).cuda()
    center = torch.zeros(128, device="cuda")
    opt = torch.optim.AdamW(
        [*student.parameters(), *predict.parameters()], lr=0.0006, weight_decay=0.03
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs * steps, eta_min=0.00003
    )
    for epoch in range(1, epochs + 1):
        tic = time.monotonic()
        for a, b in loader:
            x = cuda(torch.cat([a, b]))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                z = student(x)
                t = None if method == "simclr" else target(x)
            loss = objective(method, z, t, center, predict)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            opt.step()
            schedule.step()
            if method != "simclr":
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(target.parameters()), list(student.parameters()), 0.01
                    )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite SSL loss")
        print(
            method,
            epoch,
            round(loss.item(), 5),
            "spread",
            round(F.normalize(z.detach()).std(0).mean().item(), 5),
            "seconds",
            round(time.monotonic() - tic, 1),
            flush=True,
        )
    encoder = (student if method == "simclr" else target).encoder
    save(
        {
            "model": encoder.state_dict(),
            "config": {
                "fold": 0,
                "arch": "wide",
                "method": method,
                "epochs": epochs,
                "steps": steps,
                "size": 80,
            },
        },
        out / "best.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["simclr", "byol", "dino"])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int, default=32)
    a = p.parse_args()
    run(a.method, a.epochs, a.steps)
