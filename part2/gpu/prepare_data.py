"""Build the full-run data volume for the LLM's code from Part I's data, without changing that code.

Runs inside the GPU image (run_full.sh does this) with
  /src = part2/data_full   (Kaggle archive extracted to isic_store_224/, Part I CSVs in partI/), read-only
  /vol = docker volume isic224
and writes
  /vol/store/...                       copy of Part I's 224 px store (Windows bind mounts are slow to read)
  /vol/flat/<isic_id>.jpg              relative symlinks, one per ID (166 IDs sit in two collections; first wins)
  /vol/metadata.csv                    isic_id,diagnosis_1 (Benign/Malignant) from Part I's fold CSVs
  /vol/splits/fold{k}_{train,val}.txt  Part I's exact folds; Part I also uses val as its ID test set
"""
import os
import shutil
from pathlib import Path

import pandas as pd

SRC, VOL = Path("/src"), Path("/vol")

if not (VOL / "store").exists():
    shutil.copytree(SRC / "isic_store_224", VOL / "store")

flat = VOL / "flat"
flat.mkdir(exist_ok=True)
for p in sorted((VOL / "store").rglob("*.jpg")):
    link = flat / p.name
    if not link.is_symlink():
        link.symlink_to(os.path.relpath(p, flat))

folds = sorted((SRC / "partI").glob("fold_*.csv"))
assert len(folds) == 5, folds
f0 = pd.read_csv(folds[0])
labels = pd.DataFrame({"isic_id": f0.Path.map(lambda s: Path(s).stem), "diagnosis_1": f0.label.str.capitalize()})
assert labels.groupby("isic_id").diagnosis_1.nunique().max() == 1, "an ID has two different labels"
labels.drop_duplicates("isic_id").to_csv(VOL / "metadata.csv", index=False)

(VOL / "splits").mkdir(exist_ok=True)
for f in folds:
    k = f.stem.split("_")[1]
    d = pd.read_csv(f)
    d["id"] = d.Path.map(lambda s: Path(s).stem)
    for split in ("train", "val"):
        ids = list(dict.fromkeys(d.id[d.split == split]))
        missing = [i for i in ids if not (flat / f"{i}.jpg").exists()]
        assert not missing, f"fold {k} {split}: {len(missing)} images missing, e.g. {missing[:3]}"
        (VOL / "splits" / f"fold{k}_{split}.txt").write_text("\n".join(ids) + "\n")
        print(f"fold {k} {split}: {len(ids)} ids")
print("flat images:", sum(1 for _ in flat.iterdir()), "| labelled IDs:", labels.isic_id.nunique())
