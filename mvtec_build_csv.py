#!/usr/bin/env python
"""mvtec_build_csv.py -- build the MVTec pill / metal-nut data the repo's MVTec config expects.

The authors' release ships only the ink annotation lists (data/MVTec/annotations) and a config; the CSV
builder is not included. This script rebuilds what the config needs from the public MVTec AD download
(CC BY-NC-SA 4.0; on Kaggle e.g. the `mvtec-ad` dataset attached as input):

  data/MVTec/train.csv   rows of <object>/train/good
  data/MVTec/valid.csv   rows of <object>/test/*          (the pipeline concatenates both and re-splits by k-fold)
  data/MVTec/ink_annotations.csv   Path, Object, colour   (the hand-annotated ink images, all in test/color)
  data/MVTec/<object>/<split>/<defect>/NNN.png             224x224 copies (see below)

Columns match source/config/MVTec.py: Path (relative, no leading '/'), Object ('Pill' / 'Metal nut'), a 0/1
column per class name used there (good, contamination, crack, faulty_imprint, scratch, colour, bent, flip, color)
plus split / defect / index for bookkeeping. Defect folders the config does not use as ID classes
('combined', 'pill_type') get all-zero class columns and are dropped by the repo's own selection step.

Images are resized once to 224x224 with PIL bilinear -- exactly the first step of every transform in the config
(`T.Resize((224,224))`) -- so training/evaluation read 224px PNGs instead of re-decoding 800px images 600 times.

Run from the repo root:  python mvtec_build_csv.py [--src /kaggle/input/<mvtec dataset>] [--dest data/MVTec]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

OBJECTS = {'pill': 'Pill', 'metal_nut': 'Metal nut'}
CLASS_COLS = ['good', 'contamination', 'crack', 'faulty_imprint', 'scratch', 'colour', 'bent', 'flip', 'color']
DEFECT_TO_COL = {d: d for d in CLASS_COLS if d != 'colour'}            # defect folder name == column name
ANNOT_DIR = {'pill': 'Pill', 'metal_nut': 'Metal nut'}
ANNOT_COLOURS = {'pill': ['red', 'yellow'], 'metal_nut': ['black', 'blue']}


def _norm(name: str) -> str:
    return name.lower().replace(' ', '_').replace('-', '_')


def _child(d: Path, name: str):
    """child directory of d whose normalised name equals `name` (case/space/dash-insensitive)."""
    for c in d.iterdir():
        if c.is_dir() and _norm(c.name) == name:
            return c
    return None


def find_src(given: str | None) -> dict:
    """{'pill': Path, 'metal_nut': Path}: the two category folders, each with train/ and test/ below it.
    Searches --src (default /kaggle/input) up to 5 levels deep; tolerates case, spaces and extra nesting."""
    root = Path(given or '/kaggle/input')
    if root.exists():
        stack = [(root, 0)]
        while stack:
            d, depth = stack.pop()
            try:
                pill, nut = _child(d, 'pill'), _child(d, 'metal_nut')
            except OSError:
                continue
            if pill and nut and all(_child(x, s) for x in (pill, nut) for s in ('train', 'test')):
                return {'pill': pill, 'metal_nut': nut}
            if depth < 5:
                try:
                    stack += [(c, depth + 1) for c in sorted(d.iterdir()) if c.is_dir()]
                except OSError:
                    pass
    shown = []
    if root.exists():
        for p in sorted(root.rglob('*'))[:60]:
            if p.is_dir() and len(p.relative_to(root).parts) <= 3:
                shown.append(str(p.relative_to(root)))
    raise SystemExit(f'MVTec AD pill/ and metal_nut/ (each with train/ and test/) not found under {root}. '
                     f'Pass --src <folder>. First folders seen:\n  ' + '\n  '.join(shown))


def resize_one(job):
    src, dst = job
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im.convert('RGB').resize((224, 224), Image.BILINEAR).save(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--src', default=None, help='folder containing pill/ and metal_nut/')
    ap.add_argument('--dest', default='data/MVTec')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    srcs, dest = find_src(args.src), Path(args.dest)
    print('MVTec AD source folders:', {k: str(v) for k, v in srcs.items()})

    rows, jobs = [], []
    for folder, obj in OBJECTS.items():
        base = srcs[folder]
        for split in ('train', 'test'):
            for d in sorted(p for p in _child(base, split).iterdir() if p.is_dir()):
                dname = _norm(d.name)                       # e.g. 'Faulty_Imprint' -> 'faulty_imprint'
                for img in sorted(p for p in d.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg')):
                    rel = f'{folder}/{split}/{dname}/{img.stem}.png'
                    row = {'Path': rel, 'Object': obj, 'split': split, 'defect': dname, 'index': img.stem,
                           **{c: 0 for c in CLASS_COLS}}
                    if dname in DEFECT_TO_COL:
                        row[DEFECT_TO_COL[dname]] = 1
                    rows.append(row)
                    jobs.append((img, dest / rel))
    df = pd.DataFrame(rows)
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(resize_one, jobs))
    dest.mkdir(parents=True, exist_ok=True)
    df[df['split'] == 'train'].to_csv(dest / 'train.csv', index=False)
    df[df['split'] == 'test'].to_csv(dest / 'valid.csv', index=False)

    ann = []
    for folder, obj in OBJECTS.items():
        for colour in ANNOT_COLOURS[folder]:
            f = dest / 'annotations' / ANNOT_DIR[folder] / colour
            for idx in [ln.strip() for ln in f.read_text().splitlines() if ln.strip()]:
                ann.append({'Path': f'{folder}/test/color/{idx}.png', 'Object': obj, 'colour': colour})
    ann = pd.DataFrame(ann)
    known = set(df['Path'])
    missing = [p for p in ann['Path'] if p not in known]
    assert not missing, f'annotated images not found in the MVTec download: {missing[:5]}'
    assert not ann['Path'].duplicated().any(), 'an image is annotated with two colours'
    ann.to_csv(dest / 'ink_annotations.csv', index=False)

    print(df.groupby(['Object', 'split', 'defect']).size().to_string())
    print('\nink annotations (all in test/color):')
    print(ann.groupby(['Object', 'colour']).size().to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
