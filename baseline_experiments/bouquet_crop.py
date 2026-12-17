import random

import pandas as pd
from PIL import Image, ImageOps

COORDINATES = ["x_min", "y_min", "x_max", "y_max"]


def jitter_box(box, image_size, rng=random):
    left, top, right, bottom = box
    margins = []
    for low, high, limit in [(left, right, image_size[0]), (top, bottom, image_size[1])]:
        length = high - low
        shift = rng.uniform(-0.08, 0.08) * length
        change = rng.uniform(-0.06, 0.20) * length
        margins.append((max(0, round(low + shift - change)),
                        min(limit, round(high + shift + change))))
    (left, right), (top, bottom) = margins
    return left, top, right, bottom


class BouquetCrops:
    def __init__(self, data, training, validation, safe=False):
        boxes = pd.read_csv(data / "train_crop_bouquets.csv").set_index("Id")
        examples = boxes.loc[training.Id]
        held_out = boxes.loc[validation.Id, "bouquet_id"]
        if set(examples.bouquet_id) & set(held_out):
            raise ValueError("A bouquet appears in both training and validation")
        paths = pd.read_csv(data / "train_bouquet_composition.csv").set_index("bouquet_id")["image_path"]
        self.patches = {}
        self.safe = safe
        for bouquet, group in examples.groupby("bouquet_id"):
            with Image.open(data / paths[bouquet]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            for ident, box in zip(group.index, group[COORDINATES].itertuples(index=False, name=None)):
                l, t, r, b = box
                mx, my = round((r-l) * 0.30), round((b-t) * 0.30)
                region = (max(0, l-mx), max(0, t-my), min(image.width, r+mx), min(image.height, b+my))
                local = (l-region[0], t-region[1], r-region[0], b-region[1])
                neighbors = []
                if safe:
                    other = group[group.index != ident].join(training.set_index("Id")["Target"])
                    other = other[other.Target != training.set_index("Id").loc[ident,"Target"]]
                    neighbors = [(a-region[0], b-region[1], c-region[0], d-region[1])
                                 for a,b,c,d in other[COORDINATES].itertuples(index=False,name=None)]
                self.patches[ident] = image.crop(region), local, neighbors
        self.samples = [self.patches[ident] for ident in training.Id]

    def __getitem__(self, index):
        image, box, neighbors = self.samples[index]
        new = jitter_box(box, image.size)
        if self.safe:
            def overlap(a,b):
                return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
            if any(overlap(new,other) > overlap(box,other) for other in neighbors):
                new = box
        return image.crop(new)
