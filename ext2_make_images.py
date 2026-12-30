#!/usr/bin/env python
"""ext2_make_images.py -- make the Ext2 images for one fold: clean ID test images with a coloured ring added.

The ring is drawn with the authors' generator (make_synthetic_artefacts.RandomErasing_ring, a circle around the
middle of the image like an ink mark around a lesion) and filled with one colour per condition (ext2_colours.py).
Each base image gets the same ring in every condition, so conditions only differ in colour or width.

--design soft (the second design) draws the ring at 4x resolution and shrinks it, so the edges are soft like real
ink after resizing, varies the radius, roundness and angle a little per image, and blends the colour with the skin
underneath (--opacity, default 0.5). The default --design hard is the first design: a solid ring with sharp edges.

Writes data/ISIC/ext2/fold<k>/<cond>/<image>.png, one list per condition in data/ISIC/annotations/Ext2/, rows in
test.csv, and data/ISIC/ext2/extra_sets.json (point IGE_EXTRA_SETS at it before running run_ood_eval.py).

Run from the repo root:  python ext2_make_images.py --fold 0 --n 300 [--design soft]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ext2_colours import conditions
from make_synthetic_artefacts import RandomErasing_ring

SCALE = 0.45


def ring_mask(img_t, width, seed):
    random.seed(seed)
    r = RandomErasing_ring(scale=(SCALE, SCALE), ratio=(1, 1), setting='near_centre', ring_width=width,
                           ellipse_parameter=1)
    _, H, W = img_t.shape
    h, w = r._get_artefact_area(H, W)
    i, j = r._get_erased_coordinates(H, W, h, w)
    return r._get_bool_mask(img_t, h, w, i, j)[0].numpy()


def soft_ring_alpha(width, seed, size=224, up=4):
    rng = random.Random(seed)
    scale, ellipse, angle = rng.uniform(0.38, 0.52), rng.uniform(0.85, 1.0), rng.uniform(0, 180)
    random.seed(seed)
    r = RandomErasing_ring(scale=(scale, scale), ratio=(1, 1), setting='near_centre', ring_width=width * up,
                           ellipse_parameter=ellipse, rotation_angle=angle)
    big = torch.zeros(3, size * up, size * up)
    h, w = r._get_artefact_area(size * up, size * up)
    i, j = r._get_erased_coordinates(size * up, size * up, h, w)
    m = r._rotate_mask(r._get_bool_mask(big, h, w, i, j))[0].float().numpy()
    return m.reshape(size, up, size, up).mean(axis=(1, 3))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--design', choices=['hard', 'soft'], default='hard')
    ap.add_argument('--opacity', type=float, default=0.5)
    ap.add_argument('--isic-root', default='data/ISIC')
    ap.add_argument('--id-scores', default='outputs/part1_full_runs/scores_fold{fold}.npz',
                    help='score file whose id_paths are this fold\'s ID test images')
    args = ap.parse_args()

    root = Path(args.isic_root)
    id_paths = sorted(np.load(args.id_scores.format(fold=args.fold))['id_paths'].tolist())
    base = random.Random(args.seed + args.fold).sample(id_paths, args.n)
    labels = pd.read_csv(root / 'train.csv').set_index('Path')

    conds = conditions()
    ann = root / 'annotations' / 'Ext2'
    ann.mkdir(parents=True, exist_ok=True)
    out_dir = root / 'ext2' / f'fold{args.fold}'
    lists = {c['cond']: [] for c in conds}
    masks = {}
    for idx, rel in enumerate(base):
        img = np.asarray(Image.open(root / rel).convert('RGB')).copy()
        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        for c in conds:
            key = (idx, c['width'])
            if key not in masks:
                if args.design == 'soft':
                    masks[key] = soft_ring_alpha(c['width'], args.seed * 100003 + idx) * args.opacity
                else:
                    masks[key] = ring_mask(img_t, c['width'], args.seed * 100003 + idx)
            if args.design == 'soft':
                a = masks[key][..., None]
                new = np.round(img * (1 - a) + np.array((c['R'], c['G'], c['B'])) * a).astype(np.uint8)
            else:
                new = img.copy()
                new[masks[key]] = (c['R'], c['G'], c['B'])
            dest = out_dir / c['cond'] / (Path(rel).stem + '.png')
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(new).save(dest)
            lists[c['cond']].append(dest.relative_to(root).as_posix())

    extra = {}
    for name, paths in lists.items():
        (ann / f'{name}.txt').write_text('\n'.join(paths) + '\n')
        extra[name] = {'file': f'Ext2/{name}.txt', 'role': 'synthetic', 'artefact': 'synthetic'}
    (root / 'ext2' / 'extra_sets.json').write_text(json.dumps(extra, indent=1))
    pd.DataFrame(conds).to_csv(root / 'ext2' / 'conditions.csv', index=False)

    test_csv = root / 'test.csv'
    test = pd.read_csv(test_csv)
    zero = [c for c in test.columns if c not in ('Path', 'malignant', 'benign', 'patient_id')]
    rows = []
    for name, paths in lists.items():
        for p, rel in zip(paths, base):
            mal = int(labels.loc[rel, 'malignant'])
            row = {'Path': p, 'malignant': mal, 'benign': 1 - mal, 'patient_id': Path(rel).stem}
            row.update({c: 0 for c in zero})
            rows.append(row)
    new = pd.DataFrame(rows, columns=test.columns)
    test = pd.concat([test, new[~new['Path'].isin(test['Path'])]], ignore_index=True)
    test.to_csv(test_csv, index=False)
    ring_px = {w: round(float(np.mean([(m > 0).sum() for (i, ww), m in masks.items() if ww == w])))
               for w in (2, 4, 8)}
    print(f'fold {args.fold}: {len(base)} base images x {len(conds)} conditions -> {len(rows)} images; '
          f'mean ring pixels per width {ring_px}; test.csv now {len(test)} rows')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
