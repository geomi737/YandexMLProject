import re
import tarfile
from pathlib import Path

import pandas as pd
from scipy.io import loadmat

data = Path("flower-atlas-train")
source = data / "oxford"
page = (source / "categories.html").read_text()
labels = loadmat(source / "imagelabels.mat")["labels"].ravel()
mapping = {}
for name, target in {"anthurium": 24, "snapdragon": 1, "peruvian lily": 0}.items():
    example = int(re.search(r'thumbim_(\d+)\.jpg"[^>]+alt="' + name + '"', page).group(1))
    mapping[labels[example - 1]] = target

rows = []
with tarfile.open(source / "102flowers.tgz") as archive:
    for member in archive:
        match = re.fullmatch(r"jpg/image_(\d+)\.jpg", member.name)
        if not member.isfile() or not match:
            continue
        index = int(match.group(1))
        if (label := labels[index - 1]) in mapping:
            path = source / f"image_{index:05}.jpg"
            path.write_bytes(archive.extractfile(member).read())
            rows.append((f"oxford_{index:05}", mapping[label], path.relative_to(data).as_posix()))
frame = pd.DataFrame(rows, columns=["Id", "Target", "image_path"])
assert len(frame) == 274 and frame.Id.is_unique
frame.to_csv(source / "training.csv", index=False)
print(frame.Target.value_counts())
