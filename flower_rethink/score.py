"""Use raw single-crop predictions for historical pilot comparisons, report 6-view BA separately."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score

from .train import ROOT, form_map, frames


def load(folders, fold, tr, va, te):
    results = {}
    configs = []
    for folder in folders:
        config = json.loads((folder / "config.json").read_text())
        if config["fold"] != fold or config["forms"] != [
            list(k) for k in form_map(tr)[2]
        ]:
            raise ValueError(f"Wrong fold or form map in {folder}")
        configs.append(config)
        for path in sorted(folder.glob("*.npz")):
            if path.stem in results:
                raise ValueError("Duplicate training mode")
            with np.load(path) as pack:
                np.testing.assert_array_equal(pack["train_ids"], tr.Id)
                np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
                np.testing.assert_array_equal(pack["sampling"], config["sampling"])
                z = pack["logits"]
                if z.shape != (len(va) + len(te), 6, 30) or not np.isfinite(z).all():
                    raise ValueError("Invalid logits")
                results[path.stem] = z
    if not results or any(
        any(
            cfg[key] != configs[0][key]
            for key in ("fold", "forms", "sampling", "seed", "steps")
        )
        for cfg in configs
    ):
        raise ValueError("Missing or unpaired trials")
    return results, configs[0]


def standalone_scores(frame, columns, folder):
    rows = []
    for subset in ("all", "standard", "new_bouquet"):
        part = frame if subset == "all" else frame[frame.dataset_tag == subset]
        y = part.Target.to_numpy()
        support = np.bincount(y, minlength=30)
        for key in columns:
            hit = y == part[key].to_numpy()
            recall = np.bincount(y[hit], minlength=30) / support.clip(min=1)
            rows.append(
                [
                    frame.fold.iloc[0],
                    key,
                    subset,
                    len(y),
                    hit.sum(),
                    (~hit).sum(),
                    (support > 0).sum(),
                    recall[support > 0].mean(),
                ]
            )
    table = pd.DataFrame(
        rows,
        columns=["fold", "model", "subset", "n", "correct", "errors", "classes", "ba"],
    )
    table.to_csv(folder / "scores.csv", index=False)
    return table


def check_group(out, va, te, name, prob, previous=None, standalone=False):
    folder = out / name
    folder.mkdir()
    frame = va.copy()
    n = len(va)
    controls = []
    if previous is not None:
        ref = pd.read_csv(previous)
        for col in ("Id", "Target", "fold", "bouquet_id", "dataset_tag"):
            np.testing.assert_array_equal(va[col], ref[col])
        if "pred_b" in ref:
            frame["old_spatial"] = ref.pred_b
            frame["old_gap"] = ref.pred_a
            controls = ["old_spatial", "old_gap"]
        else:
            frame["pyramid_aug_fixed1375"] = ref["pyramid_box_sharpness_fixed1.375"]
            frame["pyramid_aug"] = ref["pyramid_box_sharpness"]
            controls = ["pyramid_aug_fixed1375", "pyramid_aug"]
    for key, p in prob.items():
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        frame[key] = p[:n].argmax(1)
    columns = controls + list(prob)
    if standalone:
        summary = standalone_scores(frame, columns, folder)
    else:
        from flower_pyramid.evaluate import evaluate

        summary, paired = evaluate(frame, columns, folder)
        summary = summary.merge(paired, how="left", validate="1:1")
    for row in summary.itertuples():
        data = frame if row.subset == "all" else frame[frame.dataset_tag == row.subset]
        np.testing.assert_allclose(
            balanced_accuracy_score(data.Target, data[row.model]), row.ba
        )
    frame[["Id", "bouquet_id", "Target", "dataset_tag", *columns]].to_csv(
        folder / "validation.csv", index=False
    )
    np.savez_compressed(
        folder / "predictions.npz", ids=np.r_[va.Id, te.Id].astype(str), **prob
    )
    if "6views" in name:
        for key, p in prob.items():
            path = folder / f"submission_{name}_{key}.csv"
            te.assign(Target=p[n:].argmax(1)).to_csv(path, index=False, mode="x")
            check = pd.read_csv(path)
            np.testing.assert_array_equal(check.Id, te.Id)
            np.testing.assert_array_equal(check.Target, p[n:].argmax(1))
    print(
        name,
        summary.pivot(index="model", columns="subset", values="ba")
        .round(5)
        .to_string(),
        sep="\n",
        flush=True,
    )
    return summary.assign(experiment=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--earlier",
        type=Path,
        nargs="+",
        help="Three shorter runs used as references for the step-doubling experiment",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="No historical experiments or untracked project modules required",
    )
    args = parser.parse_args()
    tr, va, te = frames(args.fold)
    raw, config = load(args.inputs, args.fold, tr, va, te)
    prior = 0.75 * np.log(np.bincount(tr.Target))
    one = {k: softmax(z[:, 0], axis=1) for k, z in raw.items()}
    multi = {k: softmax(z.mean(1) - prior, axis=1) for k, z in raw.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    name = f"patch80_f{args.fold}_s{config['seed']}_{config['steps']}steps"
    previous = None
    if config["steps"] == 1536 and args.fold in (0, 1):
        previous = (
            ROOT
            / f"flower_localization/fold{args.fold}/validation_wide96_global_vs_spatial_box.csv"
        )
    if config["steps"] in (6144, 12288) and args.fold == 0:
        previous = Path("flower_pyramid/results/sharpness/fixed_800ep/validation.csv")
    if set(multi) == {"flat", "bags", "consensus"}:
        multi["mean3_flat_bags_consensus"] = np.mean(list(multi.values()), axis=0)
    if set(multi) == {"flat", "deep"}:
        multi["flat_deep"] = (multi["flat"] + multi["deep"]) / 2
    if args.earlier:
        short, old = load(args.earlier, args.fold, tr, va, te)
        if (
            set(short) != {"flat", "bags", "consensus"}
            or set(raw) != {"flat"}
            or config["steps"] != old["steps"] * 2
            or old["seed"] != config["seed"]
        ):
            raise ValueError("Expected matched seeds and doubled training budget")
        before = {k: softmax(z.mean(1) - prior, axis=1) for k, z in short.items()}
        one["flat_half_steps"] = softmax(short["flat"][:, 0], axis=1)
        multi = {
            "flat_half_steps": before["flat"],
            "flat": multi["flat"],
            "mean4_with_short_flat_bags_consensus": np.mean(
                [multi["flat"], *before.values()], axis=0
            ),
        }
    if args.standalone:
        previous = None
    table = [
        check_group(args.out, va, te, name + "_one", one, previous, args.standalone)
    ]
    table.append(
        check_group(
            args.out,
            va,
            te,
            name + "_6views_prior075",
            multi,
            standalone=args.standalone,
        )
    )
    if args.fold == 0 and not args.standalone:
        from round2_upgrade.score import saved

        base = saved("flower_round5/fixed", va, te)
        combined = {"round5": base}
        for key, p in multi.items():
            combined[key + "_10pct"] = 0.9 * base + 0.1 * p
        table.append(check_group(args.out, va, te, name + "_transfer", combined))
    pd.concat(table, ignore_index=True).to_csv(
        args.out / "scores.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
