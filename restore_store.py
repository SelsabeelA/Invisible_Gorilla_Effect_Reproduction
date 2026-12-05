#!/usr/bin/env python
"""restore_store.py -- make the published ISIC store usable as data/ISIC/ inside a Kaggle notebook.

Kaggle may serve the published dataset either as the original `isic_store_224.tar` or as an already
unpacked folder tree (it auto-extracts archives). This script finds whichever it is under /kaggle/input
(or --input), then
  * tar present   -> extracts it into data/ISIC/
  * folder tree   -> symlinks each top-level image folder into data/ISIC/ (no 2 GB copy; read-only is
                     fine for training/evaluation; falls back to copying if symlinks are refused)
and copies train.csv / valid.csv / test.csv next to them. Finally it checks that the images listed in
train.csv really exist and prints a directory listing if not, so a wrong layout is diagnosed in one run.

Run from the repo root:  python restore_store.py [--optional]
  --optional: do nothing (exit 0) when no dataset is attached (data-build notebook resuming from scratch)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

SKIP = {'annotations', 'metadata', 'logs', 'folds', '.raw_tmp', 'verify_originals'}
CSVS = ('train.csv', 'valid.csv', 'test.csv')


def listing(root: Path, depth=2):
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root)
        if len(rel.parts) <= depth:
            print('   ', rel)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', default='/kaggle/input')
    ap.add_argument('--dest', default='data/ISIC')
    ap.add_argument('--optional', action='store_true')
    args = ap.parse_args()
    inp, dest = Path(args.input), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    tars = sorted(glob.glob(str(inp / '**' / 'isic_store_224.tar'), recursive=True))
    csv_dirs = sorted({str(Path(p).parent) for p in glob.glob(str(inp / '**' / 'train.csv'), recursive=True)})
    if not tars and not csv_dirs:
        if args.optional:
            print('no dataset attached -> nothing to restore (building from scratch)')
            return 0
        print('NO ISIC dataset found under', inp, '- attach it via Add Input. Contents of /kaggle/input:')
        if inp.exists():
            listing(inp, 2)
        return 1

    csv_dir = Path(csv_dirs[0]) if csv_dirs else Path(tars[0]).parent
    print('dataset folder:', csv_dir)

    if tars:
        print('extracting', tars[0])
        subprocess.run(['tar', '-xf', tars[0], '-C', str(dest)], check=True)
    else:
        # the folder holding the image folders: the csv folder itself or an `isic_store_224` folder near it
        candidates = [csv_dir / 'isic_store_224', csv_dir.parent / 'isic_store_224']
        candidates += [Path(p) for p in glob.glob(str(inp / '**' / 'isic_store_224'), recursive=True)]
        candidates.append(csv_dir)
        store = next((c for c in candidates if c.is_dir()
                      and any(d.is_dir() and d.name not in SKIP for d in c.iterdir())), None)
        if store is None:
            print('could not find image folders; layout:')
            listing(csv_dir, 2)
            return 1
        print('image folders in:', store)
        for d in sorted(store.iterdir()):
            if not d.is_dir() or d.name in SKIP:
                continue
            target = dest / d.name
            if target.is_symlink() or target.exists():
                continue
            try:
                os.symlink(d, target, target_is_directory=True)
            except OSError:
                shutil.copytree(d, target)
            print('  linked', d.name)

    for name in CSVS:
        src = csv_dir / name
        if src.is_file():
            shutil.copy2(src, dest / name)
            print('  copied', name)

    import csv
    with open(dest / 'train.csv', newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    sample = rows[:: max(1, len(rows) // 300)]
    missing = [r['Path'] for r in sample if not (dest / r['Path']).is_file()]
    print(f'train.csv rows: {len(rows)}; sampled {len(sample)}, missing {len(missing)}')
    if len(missing) > 0.01 * len(sample):
        print('STORE CHECK FAILED; examples of missing paths:', missing[:5])
        print('layout of dataset folder:')
        listing(csv_dir, 2)
        return 1
    print('store OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
