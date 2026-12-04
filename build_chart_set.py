#!/usr/bin/env python
"""build_chart_set.py -- BP1 only: fetch the colour-chart OOD images and register them in test.csv.

The <10%-coverage colour-chart lists (red = similar, blue = dissimilar; see ige_lib.OOD_SETS) point
at the SONIC collection (isic-cli id 293), which build_full_csv.py never downloads. This script
fetches up to --max-per-set images per chart set one isic_id at a time, pre-resizes them to the
same 224x224 PNG-under-.jpg store format, and appends rows to data/ISIC/test.csv. The training
and evaluation scripts already concatenate test.csv when it exists; none of these images is on
the clean list, so clear_artefacts() keeps them out of the ID pool.

OOD scoring never uses the lesion label, but the repo's class filter needs one, so images whose
diagnosis_1 is not benign/malignant get benign=1 as a placeholder (reported at the end).

Resumable: images already in the store are not fetched again.
Run from the repository root:  python build_chart_set.py [--max-per-set 400]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import build_full_csv as bf
from ige_lib import OOD_SETS, load_ood_membership

SONIC_COLLECTION = 293


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isic-root', default='data/ISIC')
    ap.add_argument('--sets', nargs='*', default=['chart_red', 'chart_blue'])
    ap.add_argument('--max-per-set', type=int, default=400, help='0 = all')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--raw-tmp-root', default=None)
    ap.add_argument('--per-id-workers', type=int, default=4)
    ap.add_argument('--skip-patch', action='store_true')
    args = ap.parse_args()

    root = Path(args.isic_root)
    raw_root = Path(args.raw_tmp_root) if args.raw_tmp_root else root / '.raw_tmp'
    logs_dir = root / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_patch:
        bf.try_patch_isic_cli()

    members = load_ood_membership(root)
    rng = random.Random(args.seed)
    wanted = {}
    for name in args.sets:
        if OOD_SETS[name]['artefact'] != 'chart':
            raise SystemExit(f'{name} is not a chart set')
        paths = sorted(p for p, s in members.items() if name in s)
        if args.max_per_set and len(paths) > args.max_per_set:
            paths = sorted(rng.sample(paths, args.max_per_set))
        for p in paths:
            wanted[p] = name
        print(f'{name}: {len(paths)} images selected')

    missing = [p for p in wanted if not (root / p).is_file()]
    print(f'{len(wanted)} chart images wanted, {len(missing)} not in the store yet')

    labels = {}
    meta_csv = root / 'metadata' / f'meta_{SONIC_COLLECTION}.csv'
    (root / 'metadata').mkdir(parents=True, exist_ok=True)
    status = 'ok' if meta_csv.is_file() else bf.download_metadata(
        SONIC_COLLECTION, meta_csv, bf.DEFAULT_METADATA_TEMPLATE, logs_dir)
    if status == 'ok':
        try:
            labels, _, _ = bf.load_metadata_labels(meta_csv)
        except bf.MetadataError as exc:
            print(f'NOTE: SONIC metadata unusable ({exc}); using placeholder labels')
    else:
        print(f'NOTE: SONIC metadata download {status}; using placeholder labels')

    if missing:
        stats = {'notes': [], 'resized_now': 0}
        fetch_args = SimpleNamespace(download_extra_args=[], per_id_workers=args.per_id_workers)
        msg = bf.fetch_ids_individually(SONIC_COLLECTION, missing, fetch_args, root, raw_root,
                                        logs_dir, stats, {'count': 0, 'bytes': 0})
        print(msg)
        for note in stats['notes'][:10]:
            print('  note:', note)

    present = [p for p in wanted if (root / p).is_file() and bf.png_signature_ok(root / p)]
    header = bf.build_header(root, bf.unique_class_names())
    zero_cols = [c for c in header if c not in ('Path', 'malignant', 'benign', 'patient_id')]
    rows, placeholders = [], 0
    for p in present:
        lab = labels.get(bf.stem_of(p))
        if lab is None:
            lab, placeholders = 'benign', placeholders + 1
        row = {'Path': p, 'malignant': int(lab == 'malignant'), 'benign': int(lab == 'benign'),
               'patient_id': bf.patient_id_of(p)}
        row.update({c: 0 for c in zero_cols})
        rows.append(row)
    new = pd.DataFrame(rows, columns=header)

    test_csv = root / 'test.csv'
    if test_csv.is_file():
        old = pd.read_csv(test_csv)
        new = pd.concat([old, new], ignore_index=True).drop_duplicates('Path', keep='last')
    new.to_csv(test_csv, index=False)

    per_set = {n: sum(wanted[p] == n for p in present) for n in args.sets}
    print(f'wrote {len(new)} rows to {test_csv}; chart images present per set: {per_set}; '
          f'placeholder labels: {placeholders}; failed to fetch: {len(wanted) - len(present)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
