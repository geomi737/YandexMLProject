"""Reproduce the fixed control and compare the final one-shot aggregation network."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from flower_rethink.pretrain.compare import report
from flower_rethink.train import DATA, ROOT, frames

from .train import PSEUDO, verify


def baseline(va, te):
    folder = ROOT / "rethink_ssl_paired/Round5_fixed_f0"
    v = pd.read_csv(folder / "validation.csv")
    key = "Patch80_3models_24views_w010"
    for column in ("Id", "bouquet_id", "Target", "dataset_tag"):
        np.testing.assert_array_equal(v[column], va[column])
    with np.load(folder / "predictions.npz") as pack:
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        p = pack[key]
    template = Path("flower_rethink/pretrain/results")
    ref = pd.read_csv(
        template
        / "submission_Round5fixed90_Patch80_10_flat12288_bags6144_deep6144_24views_F0_BA83.13.csv"
    )
    np.testing.assert_array_equal(ref.Id, te.Id)
    np.testing.assert_array_equal(p.argmax(1), np.r_[v[key], ref.Target])
    return p


def read_run(folder, tr, va, te):
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["smoke"] or cfg["fold"] != 0:
        raise ValueError("This evaluation requires a full fold-0 run")
    ps = pd.read_csv(folder / "sources.csv")
    pd.testing.assert_frame_equal(ps, pd.read_csv(PSEUDO / "restored_boxes.csv"))
    verify(tr, va, ps, json.loads((PSEUDO / "generation.json").read_text()))
    with np.load(folder / "scores.npz") as pack:
        np.testing.assert_array_equal(pack["train_ids"], tr.Id)
        np.testing.assert_array_equal(pack["ids"], np.r_[va.Id, te.Id])
        z = pack["z"]
    if z.shape != (len(va) + len(te), 8, 30) or not np.isfinite(z).all():
        raise ValueError("Corrupt logits")
    return cfg, z


def replay(folder, cfg, va, te, z):
    import torch

    from .train import Net, bank, logits

    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    weights = folder / f"ema_{cfg['steps']}.pt"
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    if ckpt["step"] != cfg["steps"] or any(
        ckpt[key] != value for key, value in cfg.items()
    ):
        raise ValueError("Wrong checkpoint")
    net = Net()
    net.load_state_dict(ckpt["model"])
    net = net.to("cuda", memory_format=torch.channels_last)
    query = tuple(
        torch.cat((a, b))
        for a, b in zip(
            bank(va, DATA / "train"), bank(te, DATA / "kaggle_test"), strict=True
        )
    )
    repeat = logits(net, query, False)
    np.testing.assert_allclose(z, repeat, rtol=0, atol=1e-5)
    print(
        "Verified",
        len(repeat),
        "rows. Weight SHA256",
        hashlib.sha256(weights.read_bytes()).hexdigest(),
    )


def metrics(frame, tag, models):
    if not frame.Id.is_unique or frame.fold.nunique() != 1:
        raise ValueError("Expected distinct crops on a single holdout")
    if not frame[["Target", *models]].isin(range(30)).all().all():
        raise ValueError("Invalid prediction or target")
    rows, changes, classes = [], [], []
    report(frame, tag, list(models), rows, changes, classes)
    table = pd.DataFrame(
        rows,
        columns=[
            "experiment",
            "model",
            "control",
            "subset",
            "n",
            "groups",
            "ba",
            "errors",
            "fixed",
            "lost",
            "gain",
            "lo",
            "hi",
        ],
    )
    per_class = pd.DataFrame(
        classes,
        columns=[
            "experiment",
            "model",
            "subset",
            "Target",
            "support",
            "correct",
            "recall",
        ],
    )
    return table, per_class, pd.concat(changes, ignore_index=True)


def paired_reports(frame, models, out):
    """Keep the per-fold CSV schema of the earlier CPU probes."""
    table, per_class, edits = metrics(frame, frame.fold.iloc[0], models)
    keys = ["fold", "model", "control", "subset"]
    table = table.rename(columns={"experiment": "fold"})
    per_class = per_class.rename(columns={"experiment": "fold"})
    per_class.insert(2, "control", models[0])
    table["classes"] = per_class.groupby(keys, sort=False).recall.count().to_numpy()
    table["correct"] = table.n - table.errors
    scores = table[[*keys, "n", "correct", "errors", "classes", "ba"]]
    paired = table.loc[
        table.model != models[0],
        [*keys, "n", "groups", "fixed", "lost", "gain", "lo", "hi"],
    ]
    changed = (
        edits.loc[edits.change != "both_wrong"]
        .rename(columns={"before": "pred_a", "after": "pred_b"})
        .assign(control=models[0])
    )
    fields = [
        "fold",
        "Id",
        "Target",
        "dataset_tag",
        "bouquet_id",
        "model",
        "control",
        "pred_a",
        "pred_b",
        "change",
    ]
    for name, values in [
        ("scores", scores),
        ("paired", paired),
        ("per_class", per_class),
        ("changed_ids", changed[fields]),
    ]:
        values.to_csv(out / f"{name}.csv", mode="x", index=False)
    return scores, paired


def evaluate(out, va, te, tag, models):
    out.mkdir(exist_ok=False, parents=True)
    n = len(va)
    frame = va[["Id", "bouquet_id", "Target", "dataset_tag", "fold"]].copy()
    for name, p in models.items():
        if p.shape != (n + len(te), 30) or not np.isfinite(p).all() or p.min() < 0:
            raise ValueError(f"Bad probabilities for {name}")
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        frame[name] = p[:n].argmax(1)
    table, per_class, changes = metrics(frame, tag, list(models))
    print(table.query("subset == 'all'").round(5).to_string(index=False), flush=True)
    table.to_csv(out / "scores.csv", mode="x", index=False, float_format="%.8f")
    changes.to_csv(out / "changes.csv", mode="x", index=False)
    per_class.to_csv(out / "per_class.csv", mode="x", index=False, float_format="%.8f")
    frame.to_csv(out / "validation.csv", index=False, mode="x")
    np.savez_compressed(
        out / "predictions.npz", ids=np.r_[va.Id, te.Id].astype(str), **models
    )
    for row in table.query("subset == 'all' and gain > 0").itertuples():
        sub = te.assign(Target=models[row.model][n:].argmax(1))
        path = out / f"submission_{tag}_{row.model}_f0_BA{row.ba * 100:.2f}.csv"
        sub.to_csv(path, mode="x", index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path), sub)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tr, va, te = frames(0)
    cfg, z = read_run(args.folder, tr, va, te)
    if args.verify:
        replay(args.folder, cfg, va, te, z)
    control = baseline(va, te)
    prior = 0.35 * np.log(np.bincount(tr.Target))
    p = softmax(z.mean(1) - prior, axis=1)
    models = {
        "reference": control,
        "single": softmax(z[:, 0], axis=1),
        "tta8": p,
        "reference80_tta8_20": 0.8 * control + 0.2 * p,
    }
    evaluate(args.out, va, te, f"OSA112_s{cfg['seed']}_{cfg['steps']}steps", models)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
