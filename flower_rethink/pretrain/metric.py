"""Use relations between distinct training bouquets as additional supervision."""

import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..train import ROOT


def cross_bouquet_loss(features, group, targets, temperature=0.1):
    features = F.normalize(features, dim=1)
    eligible = group[:, None] != group[None, :]
    positive = eligible & (targets[:, None] == targets[None, :])
    sim = (features @ features.T) / temperature
    logp = sim.masked_fill(~eligible, -1e4).log_softmax(dim=1)
    count = positive.sum(1)
    loss = -(logp * positive).sum(1) / count.clamp_min(1)
    return loss.sum() / (count > 0).sum().clamp_min(1)


def centered_gram(features):
    x = F.normalize(features - features.mean(0), dim=1)
    return x @ x.T


def relation_loss(features, group, teachers):
    mask = group[:, None] != group[None, :]
    target = torch.stack([centered_gram(t) for t in teachers]).mean(0)
    errors = (centered_gram(features) - target).square()
    return (errors * mask).sum() / mask.sum().clamp_min(1)


class Metric:
    def __init__(self, mode, tr, lam, fold):
        self.active = (lam >= 0.95).tolist()
        self.groups = torch.tensor(pd.factorize(tr.bouquet_id)[0], device="cuda")
        self.targets = torch.tensor(tr.Target.to_numpy(), device="cuda")
        self.teachers = []
        self.hashes = {}
        if mode == "relations":
            if fold != 0:
                raise ValueError("Both original bilinear models exist only on fold 0")
            for arch in ("se800", "parallel"):
                path = ROOT / "flower_local" / f"{arch}_f0.npz"
                with np.load(path) as cache:
                    np.testing.assert_array_equal(cache["ids"][: len(tr)], tr.Id)
                    # The leading 256 of 1024 columns are layer3 global means.
                    block = cache["middle"][: len(tr), :256].copy()
                if block.shape != (len(tr), 256) or not np.isfinite(block).all():
                    raise ValueError("Invalid teacher features")
                self.hashes[arch] = hashlib.sha256(block.tobytes()).hexdigest()
                self.teachers.append(torch.tensor(block, device="cuda").float())
        elif mode != "supcon":
            raise ValueError(mode)

    def __call__(self, h, ids):
        g = self.groups[ids]
        if self.teachers:
            return 8.0 * relation_loss(h[:, :256], g, [t[ids] for t in self.teachers])
        return 0.1 * cross_bouquet_loss(h, g, self.targets[ids])
