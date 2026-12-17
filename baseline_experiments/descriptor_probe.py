"""Quick comparison on the same bouquet folds using simple image descriptors."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def descriptor(image):
    pixels = np.asarray(image, dtype=np.float32) / 255
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    features = []
    for row in np.array_split(pixels, 2):
        for tile in np.array_split(row, 2, axis=1):
            for channel in tile.transpose(2, 0, 1):
                features.extend(np.histogram(channel, bins=16, range=(0, 1))[0] / channel.size)
                dy, dx = np.gradient(channel)
                orientation = np.arctan2(dy, dx) % np.pi
                features.extend(np.histogram(orientation, bins=8, range=(0, np.pi),
                                             weights=np.hypot(dx, dy))[0] / channel.size)
    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    data = parser.parse_args().data
    labels = pd.read_csv(data / "train.csv")
    output = Path(__file__).with_name("descriptor_results.csv")
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "size", "fold", "balanced_accuracy"])
        for mode, fill in [("RGB", (124, 116, 104)), ("L", 116)]:
            for size in (80, 128):
                features = []
                for crop_id in labels.Id:
                    with Image.open(data / "train" / f"{crop_id}.jpg") as source:
                        crop = ImageOps.exif_transpose(source).convert(mode)
                        crop = ImageOps.pad(crop, (size, size), method=Image.Resampling.BILINEAR, color=fill)
                        features.append(descriptor(crop))
                features = np.array(features)
                for fold in (0, 1, 2):
                    train = labels.fold != fold
                    model = make_pipeline(StandardScaler(), LogisticRegression(
                        class_weight="balanced", max_iter=1000, C=0.1))
                    with threadpool_limits(limits=1):
                        model.fit(features[train], labels.Target[train])
                        predictions = model.predict(features[~train])
                    writer.writerow([mode, size, fold, balanced_accuracy_score(labels.Target[~train], predictions)])
                    stream.flush()


if __name__ == "__main__":
    main()
