"""Download a small ISIC sample for the sandbox smoke test, in isic-cli's layout:
<out>/<isic_id>.jpg plus <out>/metadata.csv (nested metadata flattened, as isic-cli does).
Takes N random images from training_data.txt, every red-ink image and N_INK black-ink images.

    python fetch_sample.py [OUT_DIR] [N] [N_INK]        # defaults: data_sample 200 30

ponytail: 256 px thumbnails, enough to test the code; use isic-cli full images for real runs.
"""
import csv
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
ANN = HERE / "inputs" / "annotations" / "ISIC"
API = "https://api.isic-archive.com/api/v2/images/{}/"


def ids(path):
    return sorted(set(re.findall(r"ISIC_\d+", path.read_text())))


def fetch(isic_id, out):
    try:
        with urllib.request.urlopen(API.format(isic_id), timeout=30) as r:
            d = json.load(r)
        urllib.request.urlretrieve(d["files"]["thumbnail_256"]["url"], out / f"{isic_id}.jpg")
    except Exception as e:  # some listed images are no longer public
        print("skip", isic_id, e)
        return None
    row = {"isic_id": isic_id, "attribution": d.get("attribution"), "copyright_license": d.get("copyright_license")}
    for group in (d.get("metadata") or {}).values():
        row.update(group)
    return row


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data_sample"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    n_ink = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    rng = random.Random(0)
    want = (rng.sample(ids(ANN / "Training data" / "training_data.txt"), n)
            + ids(ANN / "Ink_annotations" / "red.txt")
            + rng.sample(ids(ANN / "Ink_annotations" / "black.txt"), n_ink))
    want = list(dict.fromkeys(want))
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(lambda i: fetch(i, out), want) if r]

    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}/{len(want)} images saved to {out}")
