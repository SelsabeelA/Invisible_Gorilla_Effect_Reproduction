#!/usr/bin/env python
"""fetch_missing_clean.py -- add the clean-list images our store is missing, so we train on the full set.

The first data build capped the 2020 collection, because isic-cli downloads full-size images (~100 GB for
that collection). Here every clean-list image that isn't in train.csv yet is fetched from the ISIC API one
at a time, resized exactly like the rest of the store (build_full_csv.pre_resize_to_store) and the original
is deleted, so only the 224x224 copies are kept. The label comes from the API (diagnosis_1); images that
aren't benign or malignant are left out, same rule as build_full_csv.py. New rows are added to train.csv.

Resumable: images already on disk are not downloaded again (only their label is looked up).
Run from the repo root:  python fetch_missing_clean.py [--limit 20 to test]
"""
from __future__ import annotations

import argparse
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

import build_full_csv as bf
from fetch_extra_ood import image_info, label_of


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isic-root', default='data/ISIC')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='only try this many images (quick test)')
    args = ap.parse_args()

    root = Path(args.isic_root)
    clean = list(dict.fromkeys(bf.read_path_list(root / 'annotations' / 'Training data' / 'training_data.txt')))
    train_csv = root / 'train.csv'
    old = pd.read_csv(train_csv)
    have = set(old['Path'])
    missing = [p for p in clean if p not in have]
    if args.limit:
        missing = missing[:args.limit]
    print(f'clean list {len(clean)}, in train.csv {len(old)}, missing {len(missing)}', flush=True)

    s = requests.Session()
    tmp = Path(tempfile.mkdtemp(prefix='isic_clean_'))
    labels, errors = {}, []

    def one(rel):
        isic_id = bf.patient_id_of(rel)
        for attempt in range(3):
            try:
                info = image_info(s, isic_id)
                labels[rel] = label_of(info)
                dest = root / rel
                if labels[rel] and not (dest.is_file() and bf.png_signature_ok(dest)):
                    raw = tmp / f'{isic_id}.img'
                    with s.get(info['files']['full']['url'], stream=True, timeout=300) as r:
                        r.raise_for_status()
                        with open(raw, 'wb') as fh:
                            for chunk in r.iter_content(1 << 20):
                                fh.write(chunk)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    bf.pre_resize_to_store(raw, dest)
                    raw.unlink()
                return True
            except Exception as exc:
                if attempt == 2:
                    errors.append(f'{isic_id}: {type(exc).__name__}: {exc}')
                    return False
                time.sleep(5 * (attempt + 1))

    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, ok in enumerate(pool.map(one, missing), 1):
            done += ok
            if i % 500 == 0 or i == len(missing):
                print(f'  {i}/{len(missing)} tried, {done} ok', flush=True)
    for e in errors[:5]:
        print('  failed:', e)

    header = list(old.columns)
    zero_cols = [c for c in header if c not in ('Path', 'malignant', 'benign', 'patient_id')]
    rows, no_label = [], 0
    for p in missing:
        if p not in labels:
            continue
        lab = labels[p]
        if lab is None:
            no_label += 1
            continue
        if not ((root / p).is_file() and bf.png_signature_ok(root / p)):
            continue
        row = {'Path': p, 'malignant': int(lab == 'malignant'), 'benign': int(lab == 'benign'),
               'patient_id': bf.patient_id_of(p)}
        row.update({c: 0 for c in zero_cols})
        rows.append(row)
    new = pd.DataFrame(rows, columns=header)
    out = pd.concat([old, new], ignore_index=True)
    out.to_csv(train_csv, index=False)
    print(f'train.csv: {len(old)} -> {len(out)} rows (+{len(new)}, malignant {int(new["malignant"].sum())}); '
          f'no benign/malignant label: {no_label}; failed: {len(errors)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
