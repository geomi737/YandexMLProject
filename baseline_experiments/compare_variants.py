import itertools
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

folder = Path(__file__).resolve().parent
data = Path(sys.argv[1]).resolve()
settings = ("color", "background", "intermediate", "multiscale", "hard", "balanced-loss")


def run(epochs, features=(), bouquet=True, train=False):
    base = f"{'bouquet_' if bouquet else ''}compact_rgb_112_fold0_{epochs}ep"
    stem = "_".join(sorted(features) + [base])
    command = [sys.executable, str(folder / "run.py"), str(data), "--compact",
               "--size", "112", "--epochs", str(epochs)]
    if bouquet:
        command += ["--bouquet-crops"]
    if features:
        command += ["--variants", *features]
    history_file = folder / f"{stem}.csv"
    checkpoint = data / f"{stem}.pt"
    if train and not history_file.exists():
        subprocess.run(command, check=True)
    history = pd.read_csv(history_file)
    assert history.epoch.tolist() == list(range(1, epochs + 1))
    logits = folder / f"{stem}.logits.npz"
    if not logits.exists():
        subprocess.run(command + ["--export-logits", str(checkpoint)], check=True)
    print(stem, history.adjusted_ba.max(), flush=True)
    return logits, history.adjusted_ba.max()


def compare(files, output):
    scores = []
    probabilities = {}
    ground_truth = None
    ids = None
    for file in files:
        with np.load(file) as result:
            if ground_truth is None:
                ground_truth, ids = result["targets"], result["ids"]
            assert np.array_equal(ids, result["ids"]) and np.array_equal(ground_truth, result["targets"])
            logits = result["logits"]
            crop_logits = result["crop_logits"]
            correction = result["adjustment"]
            probabilities[file.stem] = {
                "regular": softmax(logits - correction, axis=1),
                "uncorrected": softmax(logits, axis=1),
                "center_tta": softmax((logits + crop_logits) / 2 - correction, axis=1),
            }

    def measure(name, probs):
        hits = ground_truth == probs.argmax(1)
        scores.append((name, np.mean([hits[ground_truth == label].mean() for label in np.unique(ground_truth)])))

    for name, views in probabilities.items():
        for view, probs in views.items():
            measure(f"{name}/{view}", probs)
    for (a, pa), (b, pb) in itertools.combinations(probabilities.items(), 2):
        for view in ("regular", "center_tta"):
            measure(f"{a}+{b}/{view}", (pa[view] + pb[view]) / 2)
    for view in ("regular", "center_tta"):
        measure(f"all/{view}", np.mean([p[view] for p in probabilities.values()], axis=0))
    table = pd.DataFrame(scores, columns=["method", "balanced_accuracy"]).sort_values(
        "balanced_accuracy", ascending=False)
    table.to_csv(folder / output, index=False)
    print(table.head(8).to_string(index=False), flush=True)


original = [run(300, bouquet=False)[0], run(300)[0]]
compare(original, "comparison_300ep_start.csv")
reference = run(120)
singles = {feature: run(120, (feature,), train=True) for feature in settings}
ranked = sorted(settings, key=lambda feature: singles[feature][1], reverse=True)
combos = [tuple(ranked[:2]), tuple(ranked[:3]), settings]
combinations = {choice: run(120, choice, train=True) for choice in combos}
compare([reference[0], *(x[0] for x in singles.values()), *(x[0] for x in combinations.values())],
        "comparison_120ep_screening.csv")
best_combo = max(combinations, key=lambda choice: combinations[choice][1])
promoted = [run(300, (ranked[0],), train=True)[0], run(300, best_combo, train=True)[0]]
compare(original + promoted, "comparison_300ep_final.csv")
