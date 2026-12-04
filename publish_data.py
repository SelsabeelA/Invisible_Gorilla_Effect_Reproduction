#!/usr/bin/env python
"""publish_data.py -- pack the built ISIC data into one Kaggle Dataset.

Staging dir contents (flat):
  isic_store_224.tar   the 224x224 PNG-under-jpg image store -- the only part
                       too big for git -- packed from the per-folder store
  train.csv / valid.csv / manifest_full.csv / build_report.txt /
  resize_verification_pairs.csv

Push: `kaggle datasets create` (first time) or `kaggle datasets version`
(updates). Inside a Kaggle notebook the CLI is expected to authenticate
automatically; if creation fails on auth, the tar is kept and manual upload
instructions are printed (upload it at kaggle.com/datasets/new as a PRIVATE
dataset named <user>/<slug>).

UNTESTED until the first run from a Kaggle session.
Run:  python publish_data.py --user <kaggle-username> [--slug isic-part1-224store]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SKIP_DIR_NAMES = {'annotations', 'metadata', 'logs', 'folds', '.raw_tmp'}
TAR_NAME = 'isic_store_224.tar'
COPY_FILES = ('train.csv', 'valid.csv', 'test.csv', 'manifest_full.csv', 'build_report.txt',
              'resize_verification_pairs.csv')


def eprint(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def store_dirs(isic_root: Path):
    return sorted(d.name for d in isic_root.iterdir()
                  if d.is_dir() and d.name not in SKIP_DIR_NAMES)


def count_files(isic_root: Path, dirs) -> int:
    n = 0
    for d in dirs:
        for p in (isic_root / d).rglob('*'):
            if p.is_file():
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isic-root', default='data/ISIC')
    ap.add_argument('--user', required=True, help='Kaggle username (dataset owner)')
    ap.add_argument('--slug', default='isic-part1-224store')
    ap.add_argument('--message', default='ISIC Part I data update')
    ap.add_argument('--staging', default=None,
                    help='staging dir (default: tempdir/publish_isic)')
    args = ap.parse_args()

    root = Path(args.isic_root)
    train = root / 'train.csv'
    if not train.is_file():
        eprint(f'ERROR: {train} missing -- run build_full_csv.py first')
        return 2
    n_train = sum(1 for _ in open(train)) - 1
    dirs = store_dirs(root)
    n_img = count_files(root, dirs)
    print(f'store: {n_img} image files in {len(dirs)} top-level dirs {dirs}; '
          f'train.csv rows: {n_train}')
    if n_train < 14000:
        print('WARNING: train.csv looks partial (<14k rows; the full non-70 build alone is ~14.6k); '
              'publishing anyway -- re-publish after the full build to update the dataset.')

    staging = Path(args.staging) if args.staging else \
        Path(tempfile.gettempdir()) / 'publish_isic'
    staging.mkdir(parents=True, exist_ok=True)
    tar_path = staging / TAR_NAME
    if not tar_path.exists():
        print(f'packing {len(dirs)} dirs -> {tar_path} (uncompressed tar; '
              f'a few GB, ~1-3 min)')
        r = subprocess.run(['tar', '-C', str(root), '-cf', str(tar_path), *dirs])
        if r.returncode != 0:
            eprint('tar failed')
            return 2
    print(f'tar size: {tar_path.stat().st_size / 1e9:.2f} GB')

    for name in COPY_FILES:
        src = root / name
        if src.is_file():
            shutil.copy2(src, staging / name)

    meta = {'title': 'ISIC Part I 224px store + CSVs',
            'id': f'{args.user}/{args.slug}',
            'licenses': [{'name': 'CC0-1.0'}]}
    (staging / 'dataset-metadata.json').write_text(json.dumps(meta, indent=2),
                                                   encoding='utf-8')

    r = subprocess.run(['kaggle', 'datasets', 'create', '-p', str(staging)],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    if r.returncode != 0 and ('already exist' in out.lower() or '409' in out):
        print('dataset exists -> pushing a new version')
        r = subprocess.run(['kaggle', 'datasets', 'version', '-p', str(staging),
                            '-m', args.message], capture_output=True, text=True)
        out = r.stdout + r.stderr
    print(out.strip()[-800:])
    if r.returncode != 0:
        print(f'\nCLI PUBLISH FAILED (often auth). Manual fallback: upload {tar_path} '
              f'plus the CSVs at https://www.kaggle.com/datasets/new (PRIVATE), name it '
              f'{args.user}/{args.slug}, then tell me the slug so the README can name it.')
        return 1
    print(f'\nPUBLISHED: https://www.kaggle.com/datasets/{args.user}/{args.slug}')
    print(f'Consumer restore: tar -xf /kaggle/input/{args.slug}/{TAR_NAME} -C data/ISIC/')
    return 0


if __name__ == '__main__':
    sys.exit(main())
