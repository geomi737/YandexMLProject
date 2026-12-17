"""Fold-local visual vocabulary for texture and petal shape with color histograms."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def extract(path):
    with Image.open(path) as source:
        image = np.array(ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"), (112, 112)))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    color = []
    for tile in [hsv, hsv[20:-20, 20:-20]]:
        hist = cv2.calcHist([tile], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
        color.extend(np.sqrt(hist.ravel() / hist.sum()))
    descriptors = []
    for scale in [8, 16]:
        points = [cv2.KeyPoint(x, y, scale) for y in range(8, 112, 12) for x in range(8, 112, 12)]
        _, desc = sift.compute(gray, points)
        descriptors.append(np.sqrt(normalize(desc, norm="l1")))
    return np.vstack(descriptors), color


def fold_kernel(descriptors, train, color):
    rng = np.random.default_rng(1043)
    sample = np.concatenate([desc[rng.choice(len(desc), 20, replace=False)]
                             for desc, keep in zip(descriptors, train) if keep])
    clusters = MiniBatchKMeans(n_clusters=64, batch_size=1024, n_init=1, random_state=1043).fit(sample)
    vectors = []
    for desc in descriptors:
        labels = clusters.predict(desc)
        vlad = np.zeros_like(clusters.cluster_centers_)
        np.add.at(vlad, labels, desc - clusters.cluster_centers_[labels])
        vlad = normalize(vlad).ravel()
        vectors.append(np.sign(vlad) * np.sqrt(abs(vlad)))
    x = normalize(np.array(vectors))
    return (rbf_kernel(x, x[train], gamma=1) +
            rbf_kernel(color, color[train], gamma=1)) / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    data = parser.parse_args().data
    table = pd.read_csv(data / "train.csv")
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create()
    descriptors, color = zip(*(extract(data / "train" / f"{ident}.jpg") for ident in table.Id))
    color = np.asarray(color, dtype=np.float32)
    rows = []
    with threadpool_limits(limits=2):
        for fold in (0, 1, 2):
            train = (table.fold != fold).to_numpy()
            kernel = fold_kernel(descriptors, train, color)
            model = SVC(kernel="precomputed", C=10, class_weight="balanced",
                        probability=True, random_state=1043)
            model.fit(kernel[train], table.Target[train])
            probabilities = model.predict_proba(kernel[~train])
            prior = table.Target[train].value_counts(normalize=True).reindex(model.classes_).to_numpy()
            balanced = normalize(probabilities / prior, norm="l1")
            frame = pd.DataFrame(balanced, columns=model.classes_.astype(str))
            frame.insert(0, "Id", table.Id[~train].to_numpy())
            frame.to_pickle(data / f"texture_fold{fold}.pkl")
            prediction = model.predict(kernel[~train])
            rows.append((fold, balanced_accuracy_score(table.Target[~train], prediction)))
            pd.DataFrame(rows, columns=["fold", "balanced_accuracy"]).to_csv(
                Path(__file__).with_name("texture_results.csv"), index=False)
