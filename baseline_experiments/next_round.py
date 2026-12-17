from pathlib import Path
import subprocess
import sys
import itertools

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

ROOT = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
OLD = [HERE / (prefix + "compact_rgb_112_fold0_300ep.logits.npz") for prefix in (
    "", "bouquet_", "color_bouquet_", "color_intermediate_multiscale_bouquet_")]
assert all(path.is_file() for path in OLD)
GROUPS = [(13, 11, 12, 6), (4, 7, 2), (2, 3, 15)]


def run(epochs, architecture=None, flags=(), fold=0, only=None, fixed=False, batch=24, steps=32, features=False):
    compact = architecture is None
    opts = [architecture] if architecture else []
    switches = []
    for flag in ("ema", "low-resolution", "metric", "mixup", "cutmix"):
        if flag in flags:
            opts.append("lowres" if flag == "low-resolution" else flag)
            switches.extend(["--mix", flag] if flag in ("mixup", "cutmix") else ["--" + flag])
    if fixed:
        opts.append("fixed")
        switches.append("--fixed-epoch")
    if only is not None:
        opts.append(f"train{only}")
        switches.extend(["--train-only-fold", str(only)])
    if steps != 32:
        opts.append(f"{steps}steps")
    if batch != 24:
        opts.append(f"batch{batch}")
    stem = "_".join(opts + [("bouquet_compact_" if compact else "bouquet_") + f"rgb_112_fold{fold}_{epochs}ep"])
    history = HERE / (stem + ".csv")
    checkpoint = ROOT / (stem + ".pt")
    logits = HERE / (stem + ".logits.npz")
    cmd = [sys.executable, str(HERE / "run.py"), str(ROOT), "--size", "112", "--epochs", str(epochs),
           "--fold", str(fold), "--batch", str(batch), "--steps", str(steps), "--bouquet-crops", *switches]
    cmd += ["--compact"] if compact else ["--architecture", architecture]
    if not history.exists():
        subprocess.run(cmd, check=True)
    records = pd.read_csv(history)
    assert records.epoch.tolist() == list(range(1, epochs + 1)), stem
    if not logits.exists() or (features and not logits.with_name(stem + ".features.npz").exists()):
        subprocess.run(cmd + ["--export-logits", str(checkpoint)] + (["--export-features"] if features else []), check=True)
    print(stem, f'{records.adjusted_ba.max():.4%}', flush=True)
    return logits


def load(path):
    with np.load(path) as a:
        return a["ids"], a["targets"], softmax(a["logits"] - a["adjustment"], axis=1)


def score(y, prob):
    return float((pd.Series(prob.argmax(1) == y).groupby(y).mean()).mean())


results = []


def report(stage, name, y, prob):
    value = score(y, prob)
    results.append((stage, name, value))
    pd.DataFrame(results, columns=["stage", "method", "balanced_accuracy"]).to_csv(
        HERE / "next_round_results.csv", index=False)
    print(stage, name, f"{value:.4%}", flush=True)
    return value


def aligned(path):
    row_ids, labels, prob = load(path)
    assert np.array_equal(ids, row_ids) and np.array_equal(y, labels)
    return prob


ids, y, _ = load(OLD[0])
base = np.mean([aligned(path) for path in OLD], axis=0)
report("reference", "four_models", y, base)
architectures = ("wide", "convnext", "efficientnet", "densenet", "se")
arch_rows = []
for arch in architectures:
    # Batch 12 reduces peak VRAM. Twice as many steps keeps image count per epoch.
    path = run(60, arch, batch=12, steps=64)
    prob = aligned(path)
    report("architecture", arch, y, prob)
    arch_rows.append((report("architecture", "reference+" + arch, y, (4 * base + prob) / 5), arch))
best_arch = max(arch_rows)[1]
arch_prob = aligned(run(300, best_arch, batch=12, steps=64))
report("architecture_300", best_arch, y, arch_prob)
report("architecture_300", "reference+" + best_arch, y, (4 * base + arch_prob) / 5)

plain = run(300, features=True)
metric = run(120, flags=("metric",), features=True)


def embedding_set(path):
    with np.load(path.with_name(path.name.replace(".logits.npz", ".features.npz"))) as a:
        assert np.array_equal(ids, a["ids"]) and np.array_equal(y, a["targets"])
        return normalize(a["train"]), a["labels"], normalize(a["valid"])


train_x, train_y, valid_x = embedding_set(plain)
specialist = base.copy()
leaders = np.argsort(base, axis=1)[:, -3:]
for group in GROUPS:
    keep = np.isin(train_y, group)
    model = LogisticRegression(class_weight="balanced", max_iter=500).fit(train_x[keep], train_y[keep])
    mask = np.isin(leaders[:, -2:], group).all(1)
    if mask.any():
        subset = specialist[np.ix_(mask, model.classes_)]
        specialist[np.ix_(mask, model.classes_)] = (
            0.5 * subset + 0.5 * subset.sum(1, keepdims=True) * model.predict_proba(valid_x[mask]))
report("specialists", "top_three", y, specialist)
for name, path in [("cross_entropy", plain), ("metric", metric)]:
    x, labels, z = embedding_set(path)
    similarity = z @ x.T
    nearest = np.argsort(similarity, axis=1)[:, -12:]
    votes = np.eye(30)[labels[nearest]]
    knn = (votes * softmax(np.take_along_axis(similarity, nearest, 1) / 0.08, axis=1)[..., None]).sum(1)
    centers = normalize(np.stack([x[labels == k].mean(0) for k in range(30)]))
    prototype = softmax((z @ centers.T) / 0.08, axis=1)
    cnn = aligned(path)
    report("embeddings", name + "_cnn", y, cnn)
    report("embeddings", name + "_knn", y, knn)
    report("embeddings", name + "_centroids", y, prototype)
    report("embeddings", name + "_blend", y, 0.7*base + 0.2*knn + 0.1*prototype)

control = aligned(run(120))
trained = {}
for flag in ("low-resolution",):
    trained[flag] = aligned(run(120, flags=(flag,)))
    report("resolution", "120_epoch_control", y, control)
    report("resolution", flag, y, trained[flag])

# Hold fold 0 out of both base models used to generate meta-training examples.
# Use fixed-epoch checkpoints to avoid selecting on the fold being predicted.
boxes = pd.read_csv(ROOT / "train_crop_bouquets.csv").set_index("Id")


def meta_data(fold, only=None):
    predictions = [load(run(60, arch, fold=fold, only=only, fixed=True))
                   for arch in (None, "se")]
    row_ids, target, first = predictions[0]
    assert np.array_equal(row_ids, predictions[1][0])
    second = predictions[1][2]
    pair = np.stack([first, second], axis=1)
    top = np.sort(pair, axis=2)[:, :, -2:]
    dimensions = boxes.loc[row_ids]
    side = np.maximum(dimensions.x_max - dimensions.x_min, dimensions.y_max - dimensions.y_min)
    features = np.concatenate([pair.reshape(len(target), -1), top[:, :, -1],
                               top[:, :, 1] - top[:, :, 0], np.log1p(side.to_numpy())[:, None]], axis=1)
    return row_ids, target, features, pair.mean(1)


meta1, meta2 = (meta_data(1, 2), meta_data(2, 1))
meta = LogisticRegression(class_weight="balanced", max_iter=500).fit(
    np.concatenate([meta1[2], meta2[2]]), np.concatenate([meta1[1], meta2[1]]))
test_ids, target, features, average = meta_data(0)
assert np.array_equal(ids, test_ids) and np.array_equal(y, target)
report("voting", "equal_weights", y, average)
learned = meta.predict_proba(features)
report("voting", "learned", y, learned)
report("voting", "learned_plus_equal", y, 0.5 * (learned + average))

for flag in ("ema", "mixup", "cutmix"):
    path = run(120, flags=(flag,))
    trained[flag] = aligned(path)
    report(flag, flag, y, trained[flag])
    if flag == "ema":
        ordinary = pd.read_csv(path.with_name(path.name.replace(".logits.npz", ".ema.csv")))
        print("EMA paired raw/EMA best", ordinary.ordinary_ba.max(), ordinary.ema_ba.max(), flush=True)
for flags in (("low-resolution", "ema"), ("low-resolution", "ema", "mixup"),
              ("low-resolution", "ema", "cutmix")):
    name = "+".join(flags)
    trained[name] = aligned(run(120, flags=flags))
    report("combinations", name, y, trained[name])
best = max(trained, key=lambda name: score(y, trained[name]))
promoted = aligned(run(300, flags=best.split("+")))
report("promoted", best, y, promoted)
for (name_a, a), (name_b, b) in itertools.combinations([
        ("reference", base), (best_arch, arch_prob), ("specialists", specialist), (best, promoted)], 2):
    report("final_blends", name_a + "+" + name_b, y, (a + b) / 2)
report("final_blends", "four_directions", y, (base + arch_prob + specialist + promoted) / 4)
