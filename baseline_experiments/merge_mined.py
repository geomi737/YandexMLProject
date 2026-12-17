from pathlib import Path
import pandas as pd

data = Path("flower-atlas-train")
old = pd.read_csv(data / "mined.csv").assign(source_pass="initial")
new = pd.read_csv(data / "mined_dense.csv").assign(source_pass="dense")
result = pd.concat([old, new], ignore_index=True)
assert result.Id.is_unique
assert len(list((data / "mined_dense_metadata").glob("*.csv"))) == 1331
for source, frame in result.groupby("source_pass"):
    folder = "mined" if source == "initial" else "mined_dense"
    assert {file.stem for file in (data / folder).glob("*.jpg")} == set(frame.Id)
    result.loc[frame.index, "image_path"] = folder + "/" + frame.Id + ".jpg"
result["train_candidate"] = (
    (result.fold != 0) & result.accepted & (result.confidence >= 0.72) & (result.similarity >= 0.76)
)
result.to_csv(data / "all_mined.csv", index=False)
print(result.groupby("source_pass").train_candidate.agg(["size", "sum"]))
