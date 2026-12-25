#!/usr/bin/env python
"""fetch_extra_ood.py -- add purple ink and the extra chart colours to the store, without isic-cli.

isic-cli stopped working for us (every metadata download failed), so this asks the ISIC API directly
for each missing image, resizes it exactly like the store (build_full_csv.pre_resize_to_store) and
appends rows to test.csv. Existing rows are kept, train.csv (ID images) and valid.csv (the ink images
already in the store) are not touched.

OOD scores don't use the lesion label, so the label comes from the API when it's there and is
benign (placeholder) otherwise, like build_chart_set.py. Charts are capped at --max-per-set images
per colour, as before; ink sets use every listed image.

Run from the repo root:  python fetch_extra_ood.py [--limit 5 to test]
"""
from __future__ import annotations

import argparse
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

import build_full_csv as bf
from ige_lib import OOD_SETS, load_ood_membership

API = 'https://api.isic-archive.com/api/v2/'
EXTRA = ['ink_purple', 'chart_orange', 'chart_yellow', 'chart_green', 'chart_black', 'chart_white']


def image_info(s: requests.Session, isic_id: str) -> dict:
    r = s.get(f'{API}images/{isic_id}/', timeout=60)
    if r.status_code == 404:
        r = s.get(f'{API}images/search/', params={'query': f'isic_id:{isic_id}', 'limit': 1}, timeout=60)
        r.raise_for_status()
        res = r.json().get('results', [])
        if not res:
            raise LookupError('not found')
        return res[0]
    r.raise_for_status()
    return r.json()


def label_of(info: dict):
    d = str(((info.get('metadata') or {}).get('clinical') or {}).get('diagnosis_1', '')).lower()
    return d if d in ('benign', 'malignant') else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isic-root', default='data/ISIC')
    ap.add_argument('--sets', nargs='*', default=EXTRA)
    ap.add_argument('--max-per-set', type=int, default=400, help='charts only, 0 = all')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='only try this many images (quick test)')
    args = ap.parse_args()

    root = Path(args.isic_root)
    members = load_ood_membership(root)
    id_pool = set(pd.read_csv(root / 'train.csv', usecols=['Path'])['Path'])
    listed = set()
    for n in ('train.csv', 'valid.csv', 'test.csv'):
        if (root / n).is_file():
            listed |= set(pd.read_csv(root / n, usecols=['Path'])['Path'])

    rng = random.Random(args.seed)
    wanted = {}
    for name in args.sets:
        paths = sorted(p for p, s in members.items() if name in s and p not in id_pool)
        if OOD_SETS[name]['artefact'] == 'chart' and args.max_per_set and len(paths) > args.max_per_set:
            paths = sorted(rng.sample(paths, args.max_per_set))
        for p in paths:
            wanted.setdefault(p, name)
        print(f'{name}: {len(paths)} images')

    missing = [p for p in wanted if not (root / p).is_file()]
    if args.limit:
        missing = missing[:args.limit]
    print(f'{len(wanted)} wanted, {len(missing)} to download', flush=True)

    s = requests.Session()
    labels, errors = {}, []
    tmp = Path(tempfile.mkdtemp(prefix='isic_'))

    def one(rel):
        isic_id = bf.patient_id_of(rel)
        try:
            info = image_info(s, isic_id)
            labels[rel] = label_of(info)
            raw = tmp / f'{isic_id}.img'
            with s.get(info['files']['full']['url'], stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(raw, 'wb') as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            bf.pre_resize_to_store(raw, root / rel)
            raw.unlink()
            return True
        except Exception as exc:
            errors.append(f'{isic_id}: {type(exc).__name__}: {exc}')
            return False

    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, ok in enumerate(pool.map(one, missing), 1):
            done += ok
            if i % 100 == 0 or i == len(missing):
                print(f'  {i}/{len(missing)} tried, {done} ok', flush=True)
    for e in errors[:5]:
        print('  failed:', e)

    present = [p for p in wanted if (root / p).is_file() and bf.png_signature_ok(root / p)]
    header = bf.build_header(root, bf.unique_class_names())
    zero_cols = [c for c in header if c not in ('Path', 'malignant', 'benign', 'patient_id')]
    rows = []
    for p in present:
        lab = labels.get(p) or 'benign'
        row = {'Path': p, 'malignant': int(lab == 'malignant'), 'benign': int(lab == 'benign'),
               'patient_id': bf.patient_id_of(p)}
        row.update({c: 0 for c in zero_cols})
        rows.append(row)
    new = pd.DataFrame(rows, columns=header)
    test_csv = root / 'test.csv'
    old = pd.read_csv(test_csv) if test_csv.is_file() else new.iloc[:0]
    out = pd.concat([old, new[~new['Path'].isin(listed)]], ignore_index=True)
    out.to_csv(test_csv, index=False)

    per_set = {n: sum(wanted[p] == n for p in present) for n in args.sets}
    print(f'test.csv: {len(old)} -> {len(out)} rows; present per set: {per_set}; failed: {len(errors)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
