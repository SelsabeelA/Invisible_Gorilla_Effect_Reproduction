#!/usr/bin/env python
"""sam_masks.py -- artefact masks with SAM, done the way the paper describes (SAM with a person giving prompts).

First pass: for each image in the chosen OOD sets, SAM gets point prompts picked from the artefact colour
(e.g. strongly red pixels for red ink) and a negative point on the lesion in the middle. We save the masks
and contact sheets to check by eye.

Fix pass: for the images that look wrong, click positive/negative points in tools/sam_click.html, export
the json and pass it with --prompts. Only those images are redone; the rest keep their first-pass mask.
Repeat until all masks fit.

SAM gives three masks per prompt. All three are saved (candidates/) and shown on the sheets, the one the
script picked marked with *. If one of the others is right, press 1/2/3 on that image in the click page
(no points needed) and apply it locally with apply_picks.py, no new SAM run needed.

Masks are made on the 224x224 store images, which is what the models see. --exclude skips images that
already have a mask (e.g. the Missouri S&T ink masks), --max-per-set takes a random sample of the rest.
Masks that look suspicious (very big, sitting on the lesion in the middle, low SAM score, no ink-coloured
pixels) are flagged and shown first on the sheets.

Run from the repo root, e.g.
  python sam_masks.py --sets ink_red --checkpoint sam_vit_h_4b8939.pth --out out_sam
  python sam_masks.py --sets ink_red --checkpoint sam_vit_h_4b8939.pth --out out_sam --prompts clicks.json
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

import ige_lib

RULES = {
    'red': lambda L, C, h: (C > 35) & ((h <= 35) | (h >= 330)),
    'orange': lambda L, C, h: (C > 35) & (h > 35) & (h <= 65),
    'yellow': lambda L, C, h: (C > 35) & (h > 65) & (h <= 105),
    'green': lambda L, C, h: (C > 15) & (h > 120) & (h <= 200),
    'blue': lambda L, C, h: (C > 20) & (h > 200) & (h <= 270),
    'purple': lambda L, C, h: (C > 20) & (h > 270) & (h < 330),
    'black': lambda L, C, h: (L < 30) & (C < 20),
    'white': lambda L, C, h: (L > 85) & (C < 10),
}


def colour_of(set_name):
    c = set_name.split('_')[-1]
    if c not in RULES:
        raise SystemExit(f'no colour rule for {set_name}')
    return c


def isic_id(path):
    return re.search(r'(ISIC_\d+)', path).group(1)


CENTRE = np.hypot(*np.meshgrid(np.arange(224) - 111.5, np.arange(224) - 111.5)) < 40


def candidates(img, colour, min_px=6, keep=3):
    from skimage.color import rgb2lab
    lab = rgb2lab(img)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360
    cand = RULES[colour](L, C, h)
    lab_cc, n = ndimage.label(cand)
    if colour == 'black' and n:
        on_lesion = np.unique(lab_cc[CENTRE & cand])
        cand = cand & ~np.isin(lab_cc, on_lesion)
        lab_cc, n = ndimage.label(cand)
    if n == 0:
        return cand, []
    sizes = ndimage.sum(cand, lab_cc, range(1, n + 1))
    order = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_px][:keep]
    clean = np.isin(lab_cc, order)
    points = []
    for k in order:
        comp = lab_cc == k
        dist = ndimage.distance_transform_edt(comp)
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        points.append([int(x), int(y)])
    return clean, points


def pick_mask(masks, scores, cand, choice=None):
    if choice is not None:
        return int(choice)
    if cand is None or cand.sum() == 0:
        return int(np.argmax(scores))
    grown = ndimage.binary_dilation(cand, iterations=1)
    ious = [(m & grown).sum() / max((m | grown).sum(), 1) for m in masks]
    return int(np.argmax(ious))


def review_reason(mask, score, cand_px, source):
    if source == 'none':
        return 'empty'
    if mask.mean() > 0.25:
        return 'big'
    if mask.sum() and (mask & CENTRE).sum() / mask.sum() > 0.3:
        return 'on lesion'
    if score < 0.8:
        return 'low score'
    if source == 'auto' and cand_px == 0:
        return 'no colour'
    return ''


def panel(img, mask, label, size=256):
    base = Image.fromarray(img).convert('RGB').resize((size, size), Image.NEAREST)
    if mask is not None:
        m = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)) > 0
        edge = m & ~ndimage.binary_erosion(m, iterations=2)
        arr = np.array(base)
        arr[edge] = [0, 255, 0]
        base = Image.fromarray(arr)
    d = ImageDraw.Draw(base)
    d.rectangle([0, 0, size, 15], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 0))
    return base


def sheets(rows, out, per_sheet=8, size=256):
    img_dir, cand_dir = out / 'originals', out / 'candidates'
    sheet_dir = out / 'sheets'
    if sheet_dir.is_dir():
        shutil.rmtree(sheet_dir)
    sheet_dir.mkdir(parents=True)
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s:s + per_sheet]
        sheet = Image.new('RGB', (4 * size, len(chunk) * size), (40, 40, 40))
        for i, row in enumerate(chunk):
            img = np.array(Image.open(img_dir / f"{row['id']}.png").convert('RGB'))
            flag = f"  CHECK: {row['review']}" if isinstance(row.get('review'), str) and row['review'] else ''
            sheet.paste(panel(img, None, f"{s + i + 1}. {row['id']} {row['set']}{flag}", size), (0, i * size))
            for k in range(3):
                f = cand_dir / f"{row['id']}_{k + 1}.png"
                if not f.is_file():
                    continue
                m = np.array(Image.open(f)) > 0
                star = ' *' if int(row.get('pick', 0) or 0) == k + 1 else ''
                sheet.paste(panel(img, m, f"{k + 1}{star}  {100 * m.mean():.1f}%", size), ((k + 1) * size, i * size))
        sheet.save(sheet_dir / f'sheet_{s // per_sheet + 1:02d}.png')


def sort_rows(rows):
    return sorted(rows, key=lambda r: (not (isinstance(r.get('review'), str) and r['review']), r['set'], r['id']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--isic-root', default='data/ISIC')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-type', default='vit_h')
    ap.add_argument('--out', default='out_sam')
    ap.add_argument('--prompts', default='')
    ap.add_argument('--exclude', default='', help='text file of ISIC ids to skip (they already have masks)')
    ap.add_argument('--max-per-set', type=int, default=0, help='random sample of this many per set, 0 = all')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    import torch
    from segment_anything import SamPredictor, sam_model_registry
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint).to(device)
    predictor = SamPredictor(sam)

    root, out = Path(args.isic_root), Path(args.out)
    img_dir, mask_dir, cand_dir = out / 'originals', out / 'masks', out / 'candidates'
    for d in (img_dir, mask_dir, cand_dir):
        d.mkdir(parents=True, exist_ok=True)
    given = json.loads(Path(args.prompts).read_text()) if args.prompts else {}
    picks = {k: int(v) for k, v in given.get('_picks', {}).items()}
    clicks = {k: v for k, v in given.items() if not k.startswith('_')}
    old = {}
    if (out / 'summary.csv').is_file():
        old = {r['id']: r for r in pd.read_csv(out / 'summary.csv').to_dict('records')}

    skip = set()
    if args.exclude:
        skip = {m.group(1) for ln in open(args.exclude) for m in [re.search(r'(ISIC_\d+)', ln)] if m}
    rows, used = [], {}
    for set_name in args.sets:
        colour = colour_of(set_name)
        paths = [ige_lib.norm_path(p) for p in ige_lib.read_list(root / 'annotations' / ige_lib.OOD_SETS[set_name]['file'])]
        paths = [p for p in dict.fromkeys(paths) if isic_id(p) not in skip]
        missing = [p for p in paths if not ige_lib.store_ok(root, p)]
        paths = [p for p in paths if ige_lib.store_ok(root, p)]
        if args.max_per_set and len(paths) > args.max_per_set:
            paths = sorted(np.random.default_rng(args.seed).choice(paths, args.max_per_set, replace=False))
        print(f'{set_name}: {len(paths)} images ({len(missing)} not in the store)')
        for rel in paths:
            iid = isic_id(rel)
            if iid in old and iid not in clicks and iid not in picks and (mask_dir / f'{iid}.png').is_file():
                rows.append(old[iid])
                continue
            img = np.array(Image.open(root / rel).convert('RGB'))
            Image.fromarray(img).save(img_dir / f'{iid}.png')
            cand, auto_pos = candidates(img, colour)
            if iid in clicks:
                pos, neg = clicks[iid].get('pos', []), clicks[iid].get('neg', [])
                choice, source = clicks[iid].get('choice'), 'clicks'
            else:
                pos, neg, choice, source = auto_pos, [], None, 'auto'
                if iid in picks:
                    choice, source = picks[iid] - 1, 'picked'
                centre = [112, 112]
                if not cand[112, 112]:
                    neg = [centre]
            for k in range(3):
                (cand_dir / f'{iid}_{k + 1}.png').unlink(missing_ok=True)
            if not pos:
                mask, score, source, k = np.zeros(img.shape[:2], bool), 0.0, 'none', -1
            else:
                predictor.set_image(img)
                coords = np.array(pos + neg, float)
                labels = np.array([1] * len(pos) + [0] * len(neg))
                masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels, multimask_output=True)
                k = pick_mask(masks, scores, cand if source == 'auto' else None, choice)
                mask, score = masks[k], float(scores[k])
                for j, m in enumerate(masks):
                    Image.fromarray((m * 255).astype(np.uint8)).save(cand_dir / f'{iid}_{j + 1}.png')
            Image.fromarray((mask * 255).astype(np.uint8)).save(mask_dir / f'{iid}.png')
            used[iid] = {'pos': pos, 'neg': neg}
            rows.append({'id': iid, 'path': rel, 'set': set_name, 'source': source, 'n_pos': len(pos),
                         'n_neg': len(neg), 'sam_score': round(score, 3),
                         'area_pct': round(100 * mask.mean(), 3),
                         'colour_px_pct': round(100 * cand.mean(), 3),
                         'pick': k + 1, 'review': review_reason(mask, score, int(cand.sum()), source)})

    rows = sort_rows(rows)
    pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)
    (out / 'prompts_used.json').write_text(json.dumps(used, indent=1))
    sheets(rows, out)
    df = pd.DataFrame(rows)
    print(df.groupby(['set', 'source']).size().to_string())
    flagged = df['review'].fillna('').astype(bool)
    print('flagged for a closer look:', int(flagged.sum()), 'of', len(df), '|', df.loc[flagged, 'review'].value_counts().to_dict())


if __name__ == '__main__':
    main()
