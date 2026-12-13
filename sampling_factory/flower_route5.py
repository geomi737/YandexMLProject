"""Choose the relative weight of texture, context and scale using image features only."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .flower_domain5 import metadata, source_gate, view_differences
from .flower_local import WORK as PREVIOUS
from .flower_stacking import predictions
from .flower_sweep import D, frames
from .sweep_report import report

WORK = Path("baseline_experiments/flower_route5")


def infer_sources(tr, v, t):
    _, _, _, known = metadata(tr, v, t)
    ids = np.concatenate([tr.Id, v.Id, t.Id])
    n = len(tr)
    target = tr.dataset_tag.eq("standard")
    source = {"pixels": known["standard"]}
    for level in ("early", "middle"):
        estimates = []
        for arch in ("se800", "parallel"):
            with np.load(PREVIOUS / f"{arch}_f0.npz") as p:
                assert np.array_equal(p["ids"], ids)
                x = p[level]
            x = StandardScaler().fit(x[:n]).transform(x).clip(-5, 5)
            model = LogisticRegression(C=8 / x.shape[1], max_iter=400)
            estimates.append(model.fit(x[:n], target).predict_proba(x[n:])[:, 1])
        source[level] = np.mean(estimates, axis=0)
    source["combined"] = np.mean(list(source.values()), axis=0)
    return source


def corrected(control, delta):
    p = (control + delta).clip(min=1e-8)
    return p / p.sum(1, keepdims=True)


def run():
    WORK.mkdir(exist_ok=True, parents=True)
    tr, v, t = frames(0)
    groups = pd.read_csv(D / "train_crop_bouquets.csv").set_index("Id").bouquet_id
    assert set(groups.loc[tr.Id]).isdisjoint(groups.loc[v.Id])
    sources = infer_sources(tr, v, t)
    reference = v.dataset_tag.eq("standard")
    rows = []
    for name, p in sources.items():
        rows.append(
            {
                "model": name,
                "auc": roc_auc_score(reference, p[: len(v)]),
                "accuracy": ((p[: len(v)] > 0.5) == reference).mean(),
            }
        )
    pd.DataFrame(rows).to_csv(WORK / "sources.csv", index=False)
    with predictions(PREVIOUS / "pool_f0", v, t) as p:
        fixed = {"control": p["zoom_median_0.75"]}
    with predictions(PREVIOUS / "blend", v, t) as p:
        extra = {"control": p["refit_0.15"]}
    differences = view_differences(tr, v, t)
    for protocol, scores in [("fixed", fixed), ("crossfit", extra)]:
        with predictions(WORK.parent / "flower_patches" / protocol, v, t) as data:
            local = data["species_whole_nearest_log"]
        for name, p in sources.items():
            gate = source_gate(p)
            for key, diff in differences.items():
                scores[name + "_" + key] = corrected(scores["control"], gate * diff)
            control = scores["control"]
            scores[name + "_local"] = control + p[:, None] * (local - control)
            scores[name + "_joint"] = corrected(
                control, gate * differences["texture"] + p[:, None] * (local - control)
            )
    with predictions(WORK.parent / "flower_domain5" / "crossfit", v, t) as data:
        np.testing.assert_allclose(
            extra["pixels_texture"], data["source_texture_1.0"], atol=1e-7
        )
    for protocol, scores in [("fixed", fixed), ("crossfit", extra)]:
        report(WORK / protocol, 0, scores)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
