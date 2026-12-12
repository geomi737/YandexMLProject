"""Fine-tune the attribute-conditioned 800-epoch networks with texture features."""

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .evaluate_multitask import load_run
from .flower_bilinear import Bilinear
from .flower_local import WORK
from .flower_refit import pixels, transform
from .flower_sweep import BASE, OUT, D, frames, save


class AttributeReadout(nn.Module):
    """Keep the original classifier and the attribute probabilities in the global branch."""

    def __init__(self, model):
        super().__init__()
        self.aux = model.aux_heads
        self.classifier = model.cond_mlp
        self.skip = model.backbone.fc if model.head_mode == "residual-mlp" else None

    def forward(self, pooled):
        probabilities = [head(pooled).softmax(1) for head in self.aux.values()]
        scores = self.classifier(torch.cat([pooled, *probabilities], 1))
        if self.skip is not None:
            scores = scores + self.skip(pooled)
        return scores


def network(name):
    model, states = load_run((BASE if name == "residual" else OUT) / name)
    model.load_state_dict(states["best"])
    model.eval()
    x = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        expected = model(x)
        model.backbone.fc = AttributeReadout(model)
        net = Bilinear(model.backbone, False).eval()
        torch.testing.assert_close(net(x), expected, atol=1e-5, rtol=1e-5)
    return net.cuda().to(memory_format=torch.channels_last)


def tune(name, images, tr, seed):
    model = network(name).train()
    torch.manual_seed(seed)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 0.00005},
            {"params": model.projections.parameters(), "lr": 0.0004},
            {"params": model.readout.parameters(), "lr": 0.0008},
        ],
        weight_decay=0.04,
        fused=True,
    )
    steps = 24 * 32
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    y = torch.tensor(tr.Target.to_numpy(), device="cuda")
    counts = tr.groupby(["Target", "dataset_tag"]).Id.transform("count").to_numpy()
    weights = (np.bincount(tr.Target)[tr.Target] ** -0.4) * counts**-0.55
    indices = (
        torch.multinomial(torch.tensor(weights), 24 * steps, replacement=True)
        .view(-1, 24)
        .cuda()
    )
    average = list(ema.parameters()) + [
        b for b in ema.buffers() if b.is_floating_point()
    ]
    current = list(model.parameters()) + [
        b for b in model.buffers() if b.is_floating_point()
    ]
    start = time.monotonic()
    for i, idx in enumerate(indices, 1):
        x = transform(images[idx], True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(model(x), y[idx], label_smoothing=0.075)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, current, 0.025)
        if i % 192 == 0:
            print(
                name,
                i,
                steps,
                round(loss.item(), 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    save(
        {"arch": name, "fold": 0, "model": ema.state_dict(), "seed": seed},
        WORK / f"{name}_texture.pt",
    )
    return ema


@torch.inference_mode()
def infer(net, images):
    results = []
    for batch in images.split(32):
        views = []
        for size in (96, 112, 128):
            for patch in (batch, batch[:, :, 10:-10, 10:-10]):
                x = transform(patch, False, size)
                with torch.autocast("cuda", torch.bfloat16):
                    views.extend([net(x).float(), net(x.flip(3)).float()])
        results.append(torch.stack(views, 1).cpu().numpy())
    return np.concatenate(results)


def run(names, predict_only):
    torch.set_num_threads(3)
    WORK.mkdir(exist_ok=True, parents=True)
    tr, v, t = frames(0)
    source = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    assert set(source.loc[tr.Id]).isdisjoint(source.loc[v.Id])
    images = pixels(tr, v, t)
    for name in names:
        if predict_only:
            state = torch.load(
                WORK / f"{name}_texture.pt", map_location="cpu", weights_only=True
            )
            assert state["arch"] == name and state["fold"] == 0
            net = network(name).eval()
            net.load_state_dict(state["model"])
        else:
            net = tune(name, images[: len(tr)], tr, 123 if name == "residual" else 745)
        logits = infer(net, images[len(tr) :])
        assert np.isfinite(logits).all()
        output = WORK / f"{name}_texture.npz"
        tmp = output.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, ids=np.concatenate([v.Id, t.Id]).astype(str), logits=logits
        )
        tmp.replace(output)
        print("Saved", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", choices=("residual", "linear800"), nargs="+")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    run(args.names, args.predict_only)
