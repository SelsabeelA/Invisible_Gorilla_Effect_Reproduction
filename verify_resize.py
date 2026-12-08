#!/usr/bin/env python
"""verify_resize.py -- check that the 224x224 pre-resize is a pipeline no-op.

For each (original, resized) pair in resize_verification_pairs.csv (written by
build_full_csv.py, which stashes the sampled raw originals under
verify_originals/), open BOTH files exactly the way the training pipeline does
-- bare ``Image.open`` as in source/dataloaders/Dataset_class.__getitem__, with
NO ``convert()`` and NO EXIF transpose -- apply the deterministic prefix of
cf.transform_test (Resize((224,224)) -> CenterCrop(224) -> ToTensor) and
require the two results to be bit-identical (torch.equal on float32 tensors).
Also checks the resized file really is PNG data under its .jpg name at 224x224.

UNTESTED: this script has not been executed on real ISIC downloads (the
authoring machine has no torchvision). Its first Kaggle run IS the validation;
build_full_csv.py's report says the same. It was written to mirror the loader
and config transform exactly, but only a real run can confirm the pre-resize
never changes what the model would see.

Run from the repository root:  python verify_resize.py [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image


def check_pair(orig_path: Path, resized_path: Path):
    """Return a list of failure reasons (empty list == pass)."""
    reasons = []
    orig = Image.open(orig_path)
    resz = Image.open(resized_path)

    if resz.format != 'PNG':
        reasons.append(f'resized file is {resz.format} data, expected PNG under the .jpg name')
    if resz.size != (224, 224):
        reasons.append(f'resized file size is {resz.size}, expected (224, 224)')

    transform = T.Compose([T.Resize((224, 224)), T.CenterCrop(224), T.ToTensor()])
    a = transform(orig)
    b = transform(resz)
    if a.shape != b.shape:
        reasons.append(f'tensor shapes differ {tuple(a.shape)} vs {tuple(b.shape)} '
                       f'(source modes: {orig.mode} vs {resz.mode})')
    elif not torch.equal(a, b):
        max_diff = (a - b).abs().max().item()
        reasons.append(f'Resize((224,224)) output differs '
                       f'(max abs tensor diff {max_diff:.3e})')
    return reasons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--pairs', default='data/ISIC/resize_verification_pairs.csv',
                        help='pairs CSV written by build_full_csv.py')
    parser.add_argument('--root', default='data/ISIC',
                        help='root the pair paths are relative to')
    parser.add_argument('--limit', type=int, default=0,
                        help='check at most N pairs (0 = all)')
    args = parser.parse_args()

    pairs_csv = Path(args.pairs)
    if not pairs_csv.is_file():
        print(f'ERROR: pairs CSV not found: {pairs_csv}')
        print('Run build_full_csv.py first; it writes the pairs file and stashes '
              'the sampled raw originals under data/ISIC/verify_originals/.')
        return 2

    print('NOTE: this verification itself has not been validated before this '
          'run (see the module docstring).')

    root = Path(args.root)
    n_pass = n_fail = 0
    with open(pairs_csv, 'r', encoding='utf-8', newline='') as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print('No pairs to check. This happens when a re-run found every image '
              'already present (no raw originals available). Re-run '
              'build_full_csv.py with --force-download on a small --collections '
              'subset to regenerate pairs.')
        return 2

    for row in rows:
        orig_path = root / row['original_path']
        resized_path = root / row['resized_path']
        label = f"[{row.get('collection', '?')}] {row['resized_path']}"
        try:
            reasons = check_pair(orig_path, resized_path)
        except Exception as exc:  # unreadable file, PIL decode error, ...
            reasons = [f'exception while checking: {type(exc).__name__}: {exc}']
        if reasons:
            n_fail += 1
            print(f'FAIL {label}')
            for reason in reasons:
                print(f'     - {reason}')
        else:
            n_pass += 1
            print(f'PASS {label}')

    print(f'\nSummary: {n_pass} passed, {n_fail} failed out of {len(rows)} pairs.')
    if n_fail:
        print('RESULT: the pre-resize is NOT equivalent to resizing the raw '
              'files in the loader -- do not trust the pre-resized store until '
              'this is understood.')
        return 1
    print('RESULT: for every sampled image, the pipeline sees bit-identical '
          'input from the pre-resized store and the raw file.')
    return 0


if __name__ == '__main__':
    sys.exit(main())