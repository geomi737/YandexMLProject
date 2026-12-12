"""Compare robust aggregation of independently saved bilinear views on all folds."""

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .flower_compare import ROOT, interval
from .flower_local import WORK
from .flower_stacking import predictions
from .flower_sweep import frames
from .sweep_report import report


def pools(z):
    z = z - z.mean(3, keepdims=True)
    yield "mean", z.mean(2)
    yield "median", np.median(z, axis=2)
    yield "trim", np.sort(z, axis=2)[:, :, 2:-2].mean(2)
    scale = z.std(3, keepdims=True).clip(min=1e-6)
    yield "normalized", (z / scale * scale.mean(2, keepdims=True)).mean(2)
    top = np.sort(z, axis=3)[:, :, :, -2:]
    margin = top[:, :, :, 1] - top[:, :, :, 0]
    for tag, factor in [("confident", 0.5), ("uncertain", -0.5)]:
        weights = softmax(factor * margin, axis=2)
        yield tag, (weights[:, :, :, None] * z).sum(2)


def views(fold, ids):
    models = ["parallel", "se800"] if fold == 0 else [f"wide_f{fold}"]
    arrays = []
    for model in models:
        sizes = []
        for size in (96, 112, 128):
            with np.load(ROOT / "flower_views3" / f"{model}_{size}.npz") as raw:
                if not np.array_equal(ids, raw["ids"]):
                    raise ValueError("Bilinear view order changed")
                sizes.append(raw["z"])
        arrays.append(np.stack(sizes, 1))
    return np.stack(arrays, 1)


def run(fold):
    tr, v, t = frames(fold)
    with predictions(ROOT / "flower_views3" / f"fold{fold}", v, t) as p:
        base = p["control"]
        control = p["mix_zoom_0.75"]
    scores = {"control": control}
    raw = views(fold, np.concatenate([v.Id, t.Id]))
    counts = np.log(np.bincount(tr.Target))
    for tag, subset in [
        ("zoom", raw[:, :, :, [0, 1, 6, 7]]),
        ("small", raw[:, :, :, :8]),
        ("full", raw),
    ]:
        z = subset.reshape(len(raw), raw.shape[1], -1, 30)
        for name, logits in pools(z):
            for power in (0.25, 0.5, 0.75):
                p = softmax(logits - power * counts, axis=2).mean(1)
                scores[f"{tag}_{name}_{power}"] = (base + p) / 2
                if name == "mean":
                    vote = softmax(z - power * counts, axis=3).mean((1, 2))
                    scores[f"{tag}_vote_{power}"] = (base + vote) / 2
                    scores[f"{tag}_geometric_{power}"] = softmax(
                        0.5 * (np.log(base.clip(min=1e-8)) + np.log(p.clip(min=1e-8))),
                        axis=1,
                    )
    np.testing.assert_allclose(scores["zoom_mean_0.75"], control, atol=2e-6)
    out = WORK / f"pool_f{fold}"
    report(out, fold, scores)
    selected = "zoom_median_0.75"
    paired = interval(v, scores[selected], control)
    print(fold, selected, paired, flush=True)
    pd.DataFrame([dict(recipe=selected, **paired)]).to_csv(
        out / "paired.csv", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for f in (0, 1, 2):
            run(f)
