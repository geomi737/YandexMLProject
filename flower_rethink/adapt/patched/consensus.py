"""Fit a cautious replacement rule using only fixed predictions on support bouquets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from flower_pyramid.evaluate import evaluate

from ..run import ROOT, SEEDS, inputs, read_prediction, splits
from .run import patch_predictions


def decisions(fixed, patch):
    a = fixed.argmax(1)
    mean = patch.mean(1)
    b = mean.argmax(1)
    r = np.arange(len(a))
    margin = np.log(fixed.clip(min=1e-8)) - np.log(mean.clip(min=1e-8))
    evidence = margin[r, b] - margin[r, a]
    votes = (patch.argmax(2) == b[:, None]).sum(1)
    masks = {"keep": np.zeros(len(a), dtype=bool)}
    for support in [4, 3]:
        for limit in [4, 3, 2, 1, 0]:
            masks[f"votes{support}_odds{limit}"] = (
                (a != b) & (votes >= support) & (evidence >= limit)
            )
    return a, b, pd.DataFrame(masks)


def fit_rule(a, b, y, groups, masks, support):
    """Reward minority-class corrections, penalize gains concentrated in one bouquet."""
    truth = y[support]
    weights = 1 / np.bincount(truth)[truth]
    delta = (b[support] == truth).astype(int) - (a[support] == truth).astype(int)
    risk = masks.iloc[support].multiply(weights * delta, axis=0)
    aggregate = risk.groupby(groups[support]).sum()
    utility = aggregate.sum() - np.sqrt((aggregate**2).sum())
    return utility.idxmax()


def learn(va, fixed, patch):
    tr, _, _, parts = inputs()
    groups = va.bouquet_id.to_numpy()
    if set(groups) & set(tr.bouquet_id):
        raise ValueError("Invalid source groups")
    y = va.Target.to_numpy()
    a, b, masks = decisions(fixed, patch)
    votes = np.zeros(len(y), dtype=int)
    rules = []
    for seed in SEEDS:
        for i, (fit, query) in enumerate(splits(groups, parts[seed].to_numpy())):
            name = fit_rule(a, b, y, groups, masks, fit)
            votes[query] += masks[name].to_numpy()[query]
            rules.append([seed, i, name])
    name = fit_rule(a, b, y, groups, masks, np.arange(len(y)))
    rules.append(["all", -1, name])
    replace = np.r_[votes >= 4, masks[name].to_numpy()[len(y) :]]
    return a, b, replace, pd.DataFrame(rules, columns=["seed", "split", "rule"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rethink_extended/consensus")
    args = parser.parse_args()
    tr, va, te, _ = inputs()
    fixed = read_prediction("flower_round5/fixed", va, te)
    patch, _ = patch_predictions(tr, va, te)
    a, b, replace, rules = learn(va, fixed, patch)
    args.out.mkdir(parents=True, exist_ok=False)
    rules.to_csv(args.out / "rules.csv", index=False, mode="x")
    print(rules.rule.value_counts())
    grouped = read_prediction("flower_round5/crossfit", va, te)
    rows = []
    n = len(va)
    ballots = pd.DataFrame({"Id": np.r_[va.Id, te.Id], "patch": b, "replace": replace})
    for label, p in [("grouped", grouped), ("fixed", fixed)]:
        original = p.argmax(1)
        # A proposed correction applies only when the old choice is still current.
        new = np.where((a == original) & replace, b, original)
        ballots[label] = original
        ballots[label + "_switch"] = new
        subset = va.assign(control=original[:n], switch=new[:n])
        folder = args.out / label
        folder.mkdir()
        scores, paired = evaluate(subset, ["control", "switch"], folder)
        table = scores.merge(paired, how="left", validate="1:1").assign(protocol=label)
        for row in table.itertuples():
            part = (
                subset
                if row.subset == "all"
                else subset[subset.dataset_tag == row.subset]
            )
            np.testing.assert_allclose(
                balanced_accuracy_score(part.Target, part[row.model]), row.ba
            )
        rows.append(table)
        for row in table.query("subset == 'all' and gain > 0").itertuples():
            csv = (
                folder
                / f"submission_R18_{label}_Patch80_gate_votes_7x5_f0_BA{row.ba * 100:.2f}.csv"
            )
            te.assign(Target=new[n:]).to_csv(csv, index=False, mode="x")
    ballots.to_csv(args.out / "ballots.csv", index=False, mode="x")
    result = pd.concat(rows, ignore_index=True)
    print(result.round(6).to_string(index=False))
    result.to_csv(args.out / "switch.csv", index=False, mode="x", float_format="%.8f")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
