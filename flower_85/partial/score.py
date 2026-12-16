"""Apply the training-only rule to cached teacher and Round 5 predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from .fit import CAP, ROOT, TEACHERS, contrasts, shortlist


def load_logits(ids, rule):
    if (
        rule["teachers"] != TEACHERS
        or rule["cap"] != CAP
        or rule["transfer"] != "matching_top_two_only"
        or rule["views"] != [0, 1, 6, 7]
    ):
        raise ValueError("Unexpected transfer rule")
    values = []
    for name, key in TEACHERS.items():
        path = ROOT / f"team_800/evaluation/{name}_best_{key}.npz"
        with np.load(path) as pack:
            np.testing.assert_array_equal(pack["ids"], ids)
            scores = pack["logits"]
        if scores.shape != (len(ids), 8, 30) or not np.isfinite(scores).all():
            raise ValueError("Invalid teacher logits")
        values.append(scores[:, rule["views"]])
    return np.stack(values, axis=1)


def replace_pair(p, pair, margin):
    """Keep the original probability mass of each pair."""
    out = p.copy()
    total = np.take_along_axis(p, pair, 1).sum(1)
    left = expit(margin) * total
    np.put_along_axis(out, pair, np.column_stack([left, total - left]), axis=1)
    return out


def predict(z, ref, rule):
    pair = shortlist(z)
    x = contrasts(z, pair)
    coef = np.array(rule["coef"])
    if coef.shape not in ((1,), (x.shape[1],)) or not np.isfinite(coef).all():
        raise ValueError("Invalid rule coefficients")
    margin = x[:, : len(coef)] @ coef
    raw = softmax(z.mean((1, 2)).astype(float), axis=1)
    revised = replace_pair(raw, pair, margin)
    # Compute in teacher order, including for anchor pairs with opposite order.
    matching = np.all(
        np.sort(shortlist(ref[:, None, None, :]), axis=1) == np.sort(pair, axis=1),
        axis=1,
    )
    delta = np.clip(margin - rule["base"] * x[:, 0], -rule["cap"], rule["cap"])
    logp = np.log(np.take_along_axis(ref, pair, 1).clip(min=1e-12))
    changed = ref.copy()
    changed[matching] = replace_pair(
        ref[matching], pair[matching], (logp[:, 0] - logp[:, 1] + delta)[matching]
    )
    return raw, revised, changed, matching


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rule = json.loads((args.fit / "rule.json").read_text())
    from flower_85.evaluate import baseline, evaluate
    from flower_rethink.train import frames

    tr, va, te = frames(0)
    training = pd.read_csv(args.fit / "pairs.csv")
    if (
        len(training) != rule["pairs"]
        or not training.bouquet_id.isin(tr.bouquet_id).all()
        or not training.image_path.isin(tr.image_path).all()
        or not training.fold.isin([1, 2]).all()
        or (len(va), va.bouquet_id.nunique(), len(te)) != (1144, 439, 676)
    ):
        raise ValueError("Wrong training or evaluation split")
    ref = baseline(va, te)
    z = load_logits(np.r_[va.Id, te.Id], rule)
    raw, revised, changed, matching = predict(z, ref, rule)
    print(
        "Matching validation and test pairs",
        matching[: len(va)].sum(),
        matching[len(va) :].sum(),
    )
    tag = "PartialComposition_R18x2_views4_w9866"
    evaluate(
        args.out, va, te, tag, {"reference": ref, "Patch10_pair_delta_cap050": changed}
    )
    evaluate(
        args.out / "teachers", va, te, tag, {"R18x2_mean": raw, "R18x2_pair": revised}
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
