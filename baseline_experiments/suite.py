import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("--wait-baseline", action="store_true")
args = parser.parse_args()
folder = Path(__file__).resolve().parent


def experiment(size, epochs, fold=0, gray=False, wait=False, compact=False):
    mode = "gray" if gray else "rgb"
    if compact:
        mode = "compact_" + mode
    path = folder / f"{mode}_{size}_fold{fold}_{epochs}ep.csv"
    if not path.exists():
        command = [sys.executable, str(folder / "run.py"), str(args.data),
                   "--size", str(size), "--epochs", str(epochs), "--fold", str(fold)]
        if compact:
            command.append("--compact")
        if gray:
            command.append("--gray")
        subprocess.run(command, check=True)
    while True:
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) == epochs:
            return max(float(row["adjusted_ba"]) for row in rows)
        if not wait:
            raise RuntimeError(f"Incomplete run: {path}")
        time.sleep(20)


compact_score = experiment(112, 120, compact=True)
if compact_score > 0.456:
    for fold in (1, 2):
        experiment(112, 120, fold, compact=True)

baseline = experiment(80, 60, wait=args.wait_baseline)
larger = experiment(128, 60)
size = 128 if larger > baseline else 80
longer = experiment(size, 120)
epochs = 120 if longer > max(baseline, larger) else 60
experiment(80, 60, gray=True)
for fold in (1, 2):
    experiment(80, 60, fold)
    if (size, epochs) != (80, 60):
        experiment(size, epochs, fold)
