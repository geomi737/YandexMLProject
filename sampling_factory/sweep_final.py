"""Combine the predefined models on fold 0 and report separately locked transfer checks."""

import numpy as np
import pandas as pd

from .sweep_queue import COLD, WARM
from .sweep_report import OUT, frames, report


def read(name, fold=0):
    _, v, t = frames(fold)
    folder = OUT / name
    assert np.array_equal(pd.read_csv(folder / "validation.csv").Id, v.Id)
    assert np.array_equal(pd.read_csv(folder / "submission_local.csv").Id, t.Id)
    with np.load(folder / "predictions.npz") as data:
        return {k: data[k] for k in data.files}


def transfer():
    rows = []
    for f, name in enumerate(["wide", "wide_f1", "wide_f2"]):
        locked = read(name + "_scales", f)
        single = read("fold" + str(f), f)
        _, v, _ = frames(f)
        candidates = {
            **locked,
            **{
                k.removeprefix(name + "_ema"): p
                for k, p in single.items()
                if k.startswith(name + "_ema")
            },
        }
        candidates["single"] = candidates.pop("")
        for key, p in candidates.items():
            ok = v.Target.eq(p[: len(v)].argmax(1))
            rows.append(
                {
                    "fold": f,
                    "recipe": key,
                    "ba": ok.groupby(v.Target).mean().mean(),
                    "accuracy": ok.mean(),
                }
            )
    table = pd.DataFrame(rows).pivot(index="recipe", columns="fold", values="ba")
    table["mean"] = table.mean(axis=1)
    print(table.to_string())
    table.to_csv(OUT / "final/transfer.csv")


def combine():
    from .sweep_eval import experts, norm

    scores = read("aggregation")
    anchor = scores["median_0.75"]
    tr, v, t = frames(0)
    with np.load(OUT / "parallel_best_team_features1.npz") as cached:
        assert np.array_equal(cached["ids"], np.concatenate([tr.Id, v.Id, t.Id]))
        features = norm(cached["features"])
    routed, _ = experts(
        features[: len(tr)], tr.Target.to_numpy(), features[len(tr) :], anchor
    )
    scores["routed_anchor"] = routed
    scores["half_routed_anchor"] = (anchor + routed) / 2
    warm = read("warm_report")
    cold = read("cold_report")
    resize = read("resize_report")
    linear = read("linear800_scales")
    contrastive = read("supcon_scales")
    for prefix, data in [
        ("warm", warm),
        ("cold", cold),
        ("resize", resize),
        ("linear800", linear),
        ("supcon_scales", contrastive),
    ]:
        for key, p in data.items():
            scores[prefix + "_" + key] = p
    candidates = {k: warm[k + "_best"] for k in WARM + ["resize160", "resize192"]}
    candidates.update({k: cold[k + "_best"] for k in COLD})
    candidates.update(
        {
            "expert": warm["parallel_best_experts"],
            "knn": warm["parallel_best_knn"],
            "centroid": warm["parallel_best_centroid"],
            "retrieval": warm["parallel_best_retrieval"],
        }
    )
    candidates.update({"linear800_" + k: p for k, p in linear.items()})
    candidates.update({"supcon_scales_" + k: p for k, p in contrastive.items()})
    if (OUT / "se800_scales/predictions.npz").exists():
        se = read("se800_scales")
        for key, p in se.items():
            scores["se800_" + key] = p
            candidates["se800_" + key] = p
            candidates["long_heads_" + key] = (p + linear[key]) / 2
    families = {
        "resize": ["resize160", "resize192"],
        "pseudo": ["soft1", "soft2"],
        "metric": ["arc", "hard", "supcon"],
        "heads": ["se", "detail", "linear"],
        "scratch": ["scratch_base", "scratch_se", "wide", "convnext"],
        "ssl": ["simclr", "byol", "dino"],
        "fine_tuned": WARM,
    }
    for group, names in families.items():
        candidates[group] = np.mean([candidates[k] for k in names], axis=0)
    candidates["long_and_short"] = (candidates["fine_tuned"] + linear["locked"]) / 2
    for name, p in candidates.items():
        scores["quarter_" + name] = 0.75 * anchor + 0.25 * p
        scores["half_" + name] = 0.5 * anchor + 0.5 * p
    report(OUT / "final", 0, scores)
    transfer()


if __name__ == "__main__":
    combine()
