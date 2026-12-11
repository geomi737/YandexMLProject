"""Compare fixed prediction recipes. Never fit a classifier on validation or Kaggle labels."""

import argparse
import hashlib

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader

from .evaluate_multitask import views
from .flower_sweep import BASE, OUT, D, Flowers, ba, build, cuda, frames
from .sweep_pseudo import teacher


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def experts(x, y, q, p):
    # Choose overlapping neighborhoods by leave-one-out nearest-neighbor confusion.
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    cm = np.zeros((30, 30))
    np.add.at(cm, (y, y[sim.argmax(1)]), 1)
    cm /= np.maximum(cm.sum(1, keepdims=True), 1)
    centers = norm(np.stack([x[y == i].mean(0) for i in range(30)]))
    affinity = cm + cm.T + 0.05 * (centers @ centers.T)
    np.fill_diagonal(affinity, np.inf)
    groups = np.argsort(-affinity, axis=1)[:, :5]
    result = np.zeros_like(p)
    eye = np.eye(30)
    for i, g in enumerate(groups):
        keep = np.isin(y, g)
        a = x[keep].astype(float)
        labels = eye[y[keep]][:, g]
        w = (len(a) / (5 * np.bincount(y[keep], minlength=30)[y[keep]]))[:, None] ** 0.5
        # Solve the smaller equivalent ridge system.
        b = a * w
        if len(a) < a.shape[1]:
            coef = b.T @ np.linalg.solve(b @ b.T + 0.5 * np.eye(len(a)), labels * w)
        else:
            coef = np.linalg.solve(
                b.T @ b + 0.5 * np.eye(a.shape[1]), b.T @ (labels * w)
            )
        local = softmax(6 * (q @ coef), axis=1)
        routed = p.copy()
        routed[:, g] = p[:, g].sum(1, keepdims=True) * local
        result += p[:, i, None] * routed
    return result, groups


def retrieval(x, y, q, p):
    x, q = norm(x), norm(q)
    sim = q @ x.T
    idx = np.argpartition(-sim, 31, axis=1)[:, :32]
    weights = softmax(np.take_along_axis(sim, idx, axis=1) / 0.045, axis=1)
    knn = np.zeros_like(p)
    np.add.at(knn, (np.arange(len(q))[:, None], y[idx]), weights)
    knn /= np.bincount(y)[None, :] ** 0.25
    knn /= knn.sum(1, keepdims=True)
    centers = norm(np.stack([x[y == i].mean(0) for i in range(30)]))
    local, groups = experts(x, y, q, p)
    return {
        "knn": knn,
        "centroid": softmax((q @ centers.T) / 0.08, axis=1),
        "experts": local,
    }, groups


@torch.inference_mode()
def extract(name, kind, fold, include_train):
    tr, v, t = frames(fold)
    if name in ("parallel", "residual"):
        assert fold == 0 and kind == "best"
        model = teacher(name)
        size = 112
        digest = "team"
    else:
        path = OUT / name / (kind + ".pt")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        s = torch.load(path, map_location="cpu", weights_only=True)
        assert s["config"]["fold"] == fold
        size = s["config"]["size"]
        model = build(s["config"].get("arch", "base"))
        model.load_state_dict(s["model"])
    path = OUT / f"{name}_{kind}_{digest}_features{int(include_train)}.npz"
    ids = np.concatenate(
        [a.Id.to_numpy(dtype=str) for a in ([tr, v, t] if include_train else [v, t])]
    )
    if path.exists():
        z = np.load(path)
        assert np.array_equal(ids, z["ids"])
        return z["z"], z["features"]
    model = model.to("cuda", memory_format=torch.channels_last).eval()
    layer = model.backbone.fc if name == "residual" else model.fc
    # Residual models use a separate conditioned correction after the backbone FC.
    feats = []
    hook = layer.register_forward_pre_hook(
        lambda module, args: feats.append(args[0].float())
    )
    zs, fs = [], []
    for frame, folder, training in ([(tr, "train", True)] if include_train else []) + [
        (v, "train", False),
        (t, "kaggle_test", False),
    ]:
        loader = DataLoader(Flowers(frame, D / folder, image_size=size), batch_size=12)
        for x, _ in loader:
            x = cuda(x)
            feats.clear()
            with torch.autocast("cuda", torch.bfloat16):
                logits = torch.stack(
                    [
                        model(a).float()
                        for a in ((x, x.flip(3)) if training else views(x))
                    ],
                    1,
                )
            fs.append(torch.stack(feats, 1).mean(1).cpu().numpy())
            if not training:
                zs.append(logits.cpu().numpy())
    hook.remove()
    z, f = np.concatenate(zs), np.concatenate(fs)
    assert len(f) == len(ids) and len(z) == len(v) + len(t)
    np.savez_compressed(path, ids=ids, z=z, features=f)
    return z, f


def baseline(v, t):
    d = BASE / "evaluation"
    assert np.array_equal(pd.read_csv(d / "validation.csv").Id, v.Id)
    assert np.array_equal(pd.read_csv(d / "submission_local.csv").Id, t.Id)
    w = np.load(d / "winner.npz")
    return np.concatenate([w["validation"], w["test"]]).astype(float)


def run(a):
    torch.set_num_threads(3)
    tr, v, t = frames(a.fold)
    y = tr.Target.to_numpy()
    prior = 0.25 * np.log(np.bincount(y))
    out = OUT / a.report
    out.mkdir(parents=True, exist_ok=True)
    scores = {} if a.fold else {"control": baseline(v, t)}
    models = []
    for spec in a.runs:
        name, _, kind = spec.partition(":")
        kind = kind or "best"
        use_features = spec in a.features
        z, f = extract(name, kind, a.fold, use_features)
        key = name + "_" + kind
        scores[key + "_plain"] = softmax(z[:, 0], axis=1)
        scores[key + "_views"] = softmax(z.mean(1), axis=1)
        p = softmax(z.mean(1) - prior, axis=1)
        scores[key] = p
        models.append(p)
        if use_features:
            extra, groups = retrieval(f[: len(y)], y, f[len(y) :], p)
            np.savetxt(out / (key + "_groups.csv"), groups, fmt="%i", delimiter=",")
            for k, b in extra.items():
                scores[key + "_" + k] = b
                scores[key + "_with_" + k] = 0.75 * p + 0.25 * b
            scores[key + "_retrieval"] = 0.7 * p + 0.1 * sum(extra.values())
        print("evaluated", spec, flush=True)
    if len(models) > 1:
        scores["all_mean"] = np.mean(models, axis=0)
    for group in a.group:
        keys = group.split(",")
        scores["mean_" + "+".join(keys)] = np.mean([scores[k] for k in keys], axis=0)
    if not a.fold:
        for k, b in list(scores.items()):
            if k != "control" and not k.endswith(("_plain", "_views")):
                scores["blend_" + k] = 0.65 * scores["control"] + 0.35 * b
    rows = []
    actual = v.Target.to_numpy()
    standard = v.dataset_tag.to_numpy() == "standard"
    for k, b in scores.items():
        assert (
            b.shape == (len(v) + len(t), 30)
            and np.isfinite(b).all()
            and np.allclose(b.sum(1), 1, atol=1e-5)
        )
        pred = b[: len(v)].argmax(1)
        rows.append(
            {
                "recipe": k,
                "ba": ba(actual, pred),
                "standard": ba(actual[standard], pred[standard]),
                "accuracy": (actual == pred).mean(),
            }
        )
    table = pd.DataFrame(rows).sort_values("ba", ascending=False, kind="stable")
    print(table.head(12).to_string(index=False), flush=True)
    table.to_csv(out / "scores.csv", index=False)
    winner = table.iloc[0].recipe
    pred = scores[winner]
    np.savez_compressed(out / "predictions.npz", **scores)
    np.savez_compressed(
        out / "winner.npz",
        recipe=winner,
        validation=pred[: len(v)],
        test=pred[len(v) :],
    )
    v["prediction"] = pred[: len(v)].argmax(1)
    v.to_csv(out / "validation.csv", index=False)
    t["Target"] = pred[len(v) :].argmax(1)
    t[["Id", "Target"]].to_csv(out / "submission_local.csv", index=False)
    import json

    (out / "arguments.json").write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("runs", nargs="+")
    p.add_argument("--features", nargs="*", default=[])
    p.add_argument("--group", action="append", default=[])
    p.add_argument("--fold", type=int, default=0)
    run(p.parse_args())
