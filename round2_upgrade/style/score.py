"""Reproduce the paired checks and test their transfer to each Round 5 control."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from flower_pyramid.data import split
from round2_upgrade.duel.residual import evaluate_group
from round2_upgrade.duel.residual import normalize as probability
from round2_upgrade.duel.run import align
from round2_upgrade.finetune import RUNS, draws
from round2_upgrade.score import DATA, ROOT, saved

from .train import ARCHS, OUT, SEED, STEPS, plan, signature


def load(tr, ps, va, te, folder):
    indices, random = draws(tr, ps, STEPS)
    sample_hash = signature(indices, random)
    prior = 0.75 * np.log(np.bincount(tr.Target, minlength=30))
    result = {}
    for arch in ARCHS:
        with np.load(RUNS / f"{arch}_f0/sharp.npz") as pack:
            checkpoint = pack["checkpoint"].item()
        scores = {}
        for mode in ("control", "style", "focus"):
            path = (
                RUNS / f"{arch}_f0/sharp.npz"
                if mode == "control"
                else folder / f"{arch}_{mode}.npz"
            )
            selected, donors = plan(tr, indices, mode == "focus")
            with np.load(path) as pack:
                checks = {
                    "ids": np.r_[va.Id, te.Id],
                    "train_ids": tr.Id,
                    "pseudo_ids": ps.Id,
                    "checkpoint": checkpoint,
                    "seed": SEED,
                    "steps": STEPS,
                    "sample_hash": signature(selected, random),
                }
                if mode != "control":
                    checks.update(indices=selected.numpy(), original_hash=sample_hash)
                if mode == "style":
                    checks.update(donors=donors.numpy())
                for key, wanted in checks.items():
                    np.testing.assert_array_equal(pack[key], wanted, err_msg=key)
                logits = pack["logits"][:, :6]
                if (
                    logits.shape != (len(va) + len(te), 6, 30)
                    or not np.isfinite(logits).all()
                ):
                    raise ValueError(f"Invalid logits in {path}")
                scores[mode] = softmax(logits.mean(1) - prior, axis=1)
        result[arch] = scores
    result["pair"] = {m: np.mean([result[a][m] for a in ARCHS], axis=0) for m in scores}
    return result


def similarities(tr, va, te, fold=0):
    """Compare every crop only with other training bouquets."""
    ids = np.r_[tr.Id, va.Id, te.Id]
    n = len(tr)
    sim = np.zeros((len(ids), n), np.float32)
    models = ARCHS if fold == 0 else ("wide",)
    for arch in models:
        with np.load(ROOT / f"flower_local/{arch}_f{fold}.npz") as pack:
            pos = align(pack, ids)
            for key, w in (("early", 0.1), ("middle", 0.3), ("late", 0.6)):
                data = pack[key][pos]
                x = normalize(data - data[:n].mean(0))
                sim += (w / len(models)) * (x @ x[:n].T)
    groups = tr.bouquet_id.to_numpy()
    sim[:n][groups[:, None] == groups[None, :]] = -np.inf
    return sim


def novelty(tr, va, te):
    """Derive a threshold from leave-one-bouquet-out training similarities only."""
    n = len(tr)
    nn = similarities(tr, va, te).max(1)
    cut = np.quantile(nn[:n], 0.2)
    return nn[n:], cut


def transfer(control, scores, unusual):
    """Use a fixed 25% weight and also check a change relative to matched training."""
    both = (scores["style"] + scores["focus"]) / 2
    blend = 0.75 * control + 0.25 * both
    shift = probability(control + 0.25 * (both - scores["control"]))
    return {
        "control": control,
        "sharp25": 0.75 * control + 0.25 * scores["control"],
        "style25": 0.75 * control + 0.25 * scores["style"],
        "focus25": 0.75 * control + 0.25 * scores["focus"],
        "both25": blend,
        "delta25": shift,
        "unusual25": np.where(unusual[:, None], blend, control),
    }


def slices(tr, va, models, unusual):
    n = len(va)
    y = va.Target.to_numpy()
    cols = ["Target", "object_type", "dataset_tag"]
    count = tr.groupby(cols).bouquet_id.nunique()
    support = count.reindex(pd.MultiIndex.from_frame(va[cols]), fill_value=0).to_numpy()
    masks = {
        "standard_bud": va.dataset_tag.eq("standard") & va.object_type.eq("bud"),
        "standard_medium_flower": va.dataset_tag.eq("standard")
        & va.object_type.eq("flower")
        & va.difficulty.eq("medium"),
        "rare_form": support <= 10,
        "common_form": support > 10,
        "low_similarity": unusual[:n],
        "other_similarity": ~unusual[:n],
    }
    rows = []
    for subset, mask in masks.items():
        for name, prob in models.items():
            good = prob[:n].argmax(1) == y
            rows.append(
                {
                    "subset": subset,
                    "model": name,
                    "n": mask.sum(),
                    "errors": (~good & mask).sum(),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=ROOT / "r2_style_eval")
    args = parser.parse_args()
    tr, va = split(DATA, 0)
    attrs = pd.read_csv(
        DATA / "train_attributes.csv", usecols=["Id", "object_type", "difficulty"]
    )
    tr, va = [f.merge(attrs, on="Id", how="left", validate="1:1") for f in (tr, va)]
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    ps = pd.read_csv(ROOT / "r2_pseudo_restored/fold_0/restored_boxes.csv")
    if (
        not ps.bouquet_id.isin(tr.bouquet_id).all()
        or ps.image_path.isin(va.image_path).any()
    ):
        raise ValueError("Wrong pseudo split")
    trials = load(tr, ps, va, te, args.input)
    nearest, cut = novelty(tr, va, te)
    unusual = nearest < cut
    print(
        "Train cutoff",
        round(cut, 5),
        "unusual valid/test",
        unusual[: len(va)].sum(),
        unusual[len(va) :].sum(),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez(
        args.out / "novelty.npz",
        ids=np.r_[va.Id, te.Id].astype(str),
        nearest=nearest,
        cut=cut,
    )
    pair = trials["pair"]
    pair["both"] = (pair["style"] + pair["focus"]) / 2
    parts = []
    for protocol in ("fixed", "crossfit"):
        control = saved("flower_round5/" + protocol, va, te)
        trials[protocol] = transfer(control, pair, unusual)
    for label, scores in trials.items():
        name = f"R18_f0_{label}_sharp6"
        evaluate_group(name, va, te, scores, args.out)
        folder = args.out / name
        summary = pd.read_csv(folder / "scores.csv").merge(
            pd.read_csv(folder / "paired.csv"), how="left", validate="1:1"
        )
        parts.append(summary.assign(experiment=label))
    pd.concat(parts, ignore_index=True).to_csv(
        args.out / "comparison.csv", mode="x", index=False, float_format="%.8f"
    )
    diagnostics = {
        **pair,
        "fixed": trials["fixed"]["control"],
        "fixed_both25": trials["fixed"]["both25"],
    }
    slices(tr, va, diagnostics, unusual).to_csv(
        args.out / "slices.csv", mode="x", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
