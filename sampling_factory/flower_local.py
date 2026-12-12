"""Compare centre and whole-crop descriptors from the fold-specific bilinear models."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .flower_refit import pixels, starting_model, transform
from .flower_sweep import frames

WORK = Path("baseline_experiments/flower_local")


def describe(block):
    n, c, h, w = block.shape
    x = block.float().reshape(n, c, -1)
    vertical = torch.linspace(-1, 1, h, device=x.device)
    horizontal = torch.linspace(-1, 1, w, device=x.device)
    distance = vertical[:, None].square() + horizontal.square()
    weight = (-2.5 * distance.flatten()).softmax(0)
    # Average and central statistics distinguish the main object from nearby flowers.
    mean = x.mean(-1)
    centre = x @ weight
    second = x.square() @ weight
    return torch.cat(
        [mean, centre, x.std(-1), (second - centre.square()).clamp_min(0).sqrt()], 1
    )


@torch.inference_mode()
def extract(images, arch, fold):
    model = (
        starting_model(fold, arch, True)
        .cuda()
        .eval()
        .to(memory_format=torch.channels_last)
    )
    net = model.backbone
    blocks = (
        [net.features[i] for i in (4, 6, 8)]
        if fold
        else [net.layer2, net.layer3, net.layer4]
    )
    captures = []
    hooks = [
        b.register_forward_hook(lambda m, a, x: captures.append(describe(x)))
        for b in blocks
    ]
    records = []
    for batch in images.split(32):
        views = []
        for size in (96, 128):
            x = transform(batch, False, size)
            for view in (x, x.flip(3)):
                captures.clear()
                with torch.autocast("cuda", torch.bfloat16):
                    logits = model(view).float()
                views.append([*captures, logits])
        records.append([torch.stack(parts).mean(0).cpu() for parts in zip(*views)])
    for hook in hooks:
        hook.remove()
    return {
        name: torch.cat(parts).numpy()
        for name, parts in zip(("early", "middle", "late", "logits"), zip(*records))
    }


def run(fold):
    tr, v, t = frames(fold)
    ids = np.concatenate([tr.Id, v.Id, t.Id]).astype(str)
    images = pixels(tr, v, t)
    for arch in ["parallel", "se800"] if fold == 0 else ["wide"]:
        print("Extracting", fold, arch, flush=True)
        result = extract(images, arch, fold)
        out = WORK / f"{arch}_f{fold}.npz"
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, ids=ids, **result)
        tmp.replace(out)
        print("Saved", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folds", type=int, nargs="+", choices=(0, 1, 2))
    torch.set_num_threads(3)
    WORK.mkdir(exist_ok=True, parents=True)
    for fold in parser.parse_args().folds:
        run(fold)
