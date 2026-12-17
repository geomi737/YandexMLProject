from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps

data = Path("flower-atlas-train")
output = data / "annotated_from_bouquets"
output.mkdir(exist_ok=True)
table = pd.read_csv(data / "train.csv").merge(
    pd.read_csv(data / "train_crop_bouquets.csv"), validate="one_to_one")
sources = pd.read_csv(data / "train_bouquet_composition.csv").set_index("bouquet_id")
for ident, group in table.groupby("bouquet_id"):
    with Image.open(data / sources.loc[ident, "image_path"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    for row in group.itertuples():
        box = (row.x_min, row.y_min, row.x_max, row.y_max)
        assert 0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height
        image.crop(box).save(output / (row.Id + ".jpg"), quality=95)
table.to_csv(data / "annotated_from_bouquets.csv", index=False)
print(len(table), table.Target.nunique(), table.bouquet_id.nunique())
