"""Learn object type from frozen local R18 features, then test two priority rules."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .encode import ARCHS, digest
from .score import DATA, ROOT, compare, saved, split
from .team.priority import attach_types, correct, membership


def pooled(cache, arch, view, tr, query, checkpoint):
    payload = torch.load(
        cache / f"{arch}_{view}.pt", map_location="cpu", weights_only=True, mmap=True
    )
    if (
        payload["checkpoint"] != checkpoint
        or payload["train_ids"] != tr.Id.tolist()
        or payload["ids"] != query
    ):
        raise ValueError("Cache provenance mismatch")
    maps = payload["maps"]
    vectors = maps.mean(-2, dtype=torch.float).numpy()
    return normalize(vectors.reshape(-1, vectors.shape[-1]))


def fit(cache, arch, tr, query):
    checksum = digest(arch)

    def get(view):
        return pooled(cache, arch, view, tr, query, checksum)

    original = get("plain")
    aug = get("sharp")
    x = np.concatenate([original, aug])
    # Each augmented copy shares the type of the original annotated crop.
    y = np.tile(tr.type_id.to_numpy(), 4)
    if not np.array_equal(np.unique(y), np.arange(6)):
        raise ValueError("Missing types")
    model = LogisticRegression(C=5, max_iter=500, tol=1.0e-6).fit(x, y)
    probs = []
    for view in ["base", "zoom", "small"]:
        probs.append(
            model.predict_proba(get(view + "_query")).reshape(2, len(query), 6)
        )
    return np.concatenate(probs).mean(0), model


def run(cache, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    tr, va = split(DATA, 0)
    tr = attach_types(tr, DATA)
    va = attach_types(va, DATA)
    te = pd.read_csv(DATA / "kaggle_test/sample_submission.csv")
    ids = va.Id.tolist() + te.Id.tolist()
    box = pd.read_csv(cache / "train_boxes.csv")
    if not box.Id.equals(tr.Id) or not box.bouquet_id.equals(tr.bouquet_id):
        raise ValueError("Unexpected crop origins")
    outputs = []
    for arch in ARCHS:
        prediction, model = fit(cache, arch, tr, ids)
        outputs.append(prediction)
        np.savez(
            out / f"{arch}.npz",
            coef=model.coef_,
            intercept=model.intercept_,
            classes=model.classes_,
            probs=prediction,
            ids=np.array(ids),
        )
    aux = np.mean(outputs, axis=0)
    types = pd.crosstab(
        va.type_id,
        aux[: len(va)].argmax(1),
        rownames=["actual"],
        colnames=["predicted"],
    ).reindex(index=range(6), columns=range(6), fill_value=0)
    print("Type accuracy", np.trace(types) / len(va))
    types.to_csv(out / "type_matrix.csv", mode="x")
    fixed = saved("flower_round5/fixed", va, te)
    stats = membership(tr)
    scores = {"fixed": fixed}
    for mode in ("priority", "soft"):
        scores[mode] = correct(fixed, aux, stats, s=0, soft=mode == "soft")
    compare(va, scores, out / "holdout")
    np.savez(out / "types.npz", ids=np.array(ids), aux=aux, **scores)
    for mode in ("priority", "soft"):
        te.assign(Target=scores[mode][len(va) :].argmax(1)).to_csv(
            out / f"submission_local_R5fixed_R18x2_6tta_object_{mode}_a05_f0.csv",
            index=False,
            mode="x",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "r2_maps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(3):
        run(args.cache, args.out)
