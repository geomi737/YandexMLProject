from pathlib import Path
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parents[1] / "flower-atlas-train"
original = pd.read_csv(root / "train.csv").merge(
    pd.read_csv(root / "train_crop_bouquets.csv"), validate="one_to_one")
extra = pd.read_csv(root / "mined.csv")
assert len(original) == 3431 and extra.Id.is_unique
sources = original[["bouquet_id", "fold", "Target"]].drop_duplicates()
assert len(extra.merge(sources, on=["bouquet_id", "fold", "Target"])) == len(extra)
assert not set(original.loc[original.fold == 0, "bouquet_id"]) & set(
    extra.loc[extra.fold != 0, "bouquet_id"])
assert {p.stem for p in (root / "mined").glob("*.jpg")} == set(extra.Id)
for row in extra.itertuples():
    with Image.open(root / "mined" / (row.Id + ".jpg")) as image:
        assert image.size == (row.x_max - row.x_min, row.y_max - row.y_min)
        image.load()

accepted = extra[extra.accepted]
training = accepted[(accepted.fold != 0) & (accepted.confidence >= 0.72)
                    & (accepted.similarity >= 0.76)]
print(extra.groupby(["fold", "accepted"]).size())
print("Training crops:", len(training), "classes:", training.Target.nunique(),
      "bouquets:", training.bouquet_id.nunique())
summary = pd.read_csv(root / "classes.csv")[["Target", "label_id"]].set_index("Target")
summary["original_train"] = original[original.fold != 0].Target.value_counts()
summary["additional_train"] = training.Target.value_counts()
summary["candidates_all_folds"] = extra.Target.value_counts()
summary.fillna(0).astype({"additional_train": int, "candidates_all_folds": int}).to_csv(
    root / "crop_counts.csv")
