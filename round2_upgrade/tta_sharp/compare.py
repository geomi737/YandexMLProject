"""Sharp-trained checkpoints only. Paired comparisons on the same held-out crops."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from ..blend import ba, read_data

ROOT = Path("baseline_experiments")
BASE = list(range(6))
VIEWS = {
    "single": [0],
    "flip2": [0, 1],
    "base6": BASE,
    "sharp175": BASE + [6, 7],
    "sharp125": BASE + [8, 9],
    "soft075": BASE + [10, 11],
    "balanced10": BASE + [8, 9, 10, 11],
}
METHODS = ("logits", "probabilities")


def load(arch, fold, tr, va, extra):
    name = f"{arch}_f{fold}"
    with (
        np.load(ROOT / f"r2_tune/{name}/sharp.npz") as orig,
        np.load(extra / f"{name}.npz") as more,
    ):
        np.testing.assert_array_equal(more["ids"], va.Id)
        np.testing.assert_array_equal(orig["ids"][: len(va)], va.Id)
        np.testing.assert_array_equal(np.sort(orig["train_ids"]), np.sort(tr.Id))
        np.testing.assert_array_equal(more["levels"], [1.25, 1.25, 0.75, 0.75])
        np.testing.assert_array_equal(more["parent"], orig["checkpoint"])
        np.testing.assert_allclose(
            orig["log_counts"], np.log(np.bincount(tr.Target, minlength=30))
        )
        z = np.concatenate((orig["logits"][: len(va)], more["logits"]), axis=1)
    if z.shape != (len(va), 12, 30) or not np.isfinite(z).all():
        raise ValueError(f"Bad logits in {name}")
    return z


def predict(z, prior, method):
    by_view = softmax(z, axis=-1) if method == "probabilities" else z
    out = []
    for views in VIEWS.values():
        # Keep the original local control's averaging order, prior and precision.
        values = [a[:, views, :].mean(1) for a in by_view]
        if method == "logits":
            score = np.mean([softmax(v - prior, axis=1) for v in values], axis=0)
        else:
            score = np.mean(values, axis=0) * np.exp(-prior)
        out.append(score.argmax(1))
    return np.stack(out, axis=1)


def summarize(meta, pred, model, method):
    data = meta.copy()
    data["model"] = model
    data["aggregation"] = method
    data[list(VIEWS)] = pred
    records = []
    for subset in ("all", "standard", "new_bouquet"):
        part = data if subset == "all" else data[data.dataset_tag == subset]
        y = part.Target.to_numpy()
        original = part.base6.to_numpy()
        control = ba(y, original)
        for key in VIEWS:
            p = part[key].to_numpy()
            delta = ba(y, p) - control
            records.append(
                {
                    "model": model,
                    "aggregation": method,
                    "subset": subset,
                    "views": key,
                    "n": len(y),
                    "bouquets": part.bouquet_id.nunique(),
                    "classes": len(np.unique(y)),
                    "BA_percent": 100 * ba(y, p),
                    "delta_vs_6_pp": 100 * delta,
                    "changed": int(sum(p != original)),
                    "fixed": int(sum((original != y) & (p == y))),
                    "lost": int(sum((original == y) & (p != y))),
                }
            )
    return data, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("flower-atlas-train"))
    parser.add_argument("--extra", type=Path, default=ROOT / "r2_tta_sharp")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train, _ = read_data(args.data)
    train = train.merge(
        pd.read_csv(args.data / "train_attributes.csv", usecols=["Id", "dataset_tag"]),
        on="Id",
        validate="1:1",
        how="left",
    )
    if not train.dataset_tag.isin(["standard", "new_bouquet"]).all():
        raise ValueError("Missing or unexpected dataset tag")
    frames = []
    results = []
    for fold in (0, 1, 2):
        va = train[train.fold == fold]
        tr = train[train.fold != fold]
        names = ["parallel", "se800", "wide"] if fold == 0 else ["wide"]
        raw = {arch: [load(arch, fold, tr, va, args.extra)] for arch in names}
        if fold == 0:
            raw["R18_pair"] = raw["parallel"] + raw["se800"]
        for arch, z in raw.items():
            prior = (0.25 if arch == "wide" else 0.75) * np.log(
                np.bincount(tr.Target, minlength=30)
            )
            for method in METHODS:
                frame, rows = summarize(
                    va, predict(z, prior, method), f"{arch}_f{fold}", method
                )
                frames.append(frame)
                results.extend(rows)
    table = pd.concat(frames, ignore_index=True)
    for method in METHODS:
        wide = table[table.model.str.startswith("wide_") & table.aggregation.eq(method)]
        if len(wide) != len(train) or not wide.Id.is_unique:
            raise ValueError("Incomplete OOF")
        _, rows = summarize(wide, wide[list(VIEWS)].to_numpy(), "wide_oof", method)
        results.extend(rows)
    scores = pd.DataFrame(results)
    for arch, filename in [("R18_pair_f0", "r18_f0"), ("wide_oof", "wide_oof")]:
        ref = pd.read_csv(Path(__file__).parents[1] / "results" / f"{filename}.csv")
        for r in ref.query("a=='sharp_6tta' and b=='sharp_8tta'").itertuples():
            pair = scores[
                (scores.model == arch)
                & (scores.aggregation == "logits")
                & (scores.subset == r.subset)
            ].set_index("views")
            np.testing.assert_allclose(
                pair.loc[["base6", "sharp175"], "BA_percent"],
                [100 * r.ba_a, 100 * r.ba_b],
                atol=1.0e-9,
                rtol=0.0,
            )
            np.testing.assert_array_equal(
                pair.loc["sharp175", ["fixed", "lost"]].to_numpy(), [r.fixed, r.lost]
            )
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(args.out / "scores.csv", index=False, mode="x", float_format="%.8f")
    table.to_csv(args.out / "predictions.csv", index=False, mode="x")
    print(
        scores[scores.subset == "all"]
        .pivot(index=["model", "aggregation"], columns="views", values="BA_percent")[
            list(VIEWS)
        ]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
