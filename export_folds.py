#!/usr/bin/env python
"""export_folds.py -- export the 5 cross-validation folds exactly as training.py builds them.

Re-uses the repo's own code path (Dataset_selection_methods + the ISIC 'setting1' selections +
StratifiedKFold(k=5, shuffle=True, random_state=dataset_seed)), so the exported fold membership
is the training/validation membership of `training.py --fold F --dataset_seed S`, not a copy of
the logic. Run it on the FINAL train.csv / valid.csv (/ test.csv), from the repo root.

Writes (data/ISIC/folds/):
  fold_0.csv .. fold_4.csv   Path, label, class, split   split in {train, val}
                             NOTE: under the authors' pipeline the held-out `val` split is BOTH
                             the early-stopping/validation set during training AND the ID test set
                             at OOD-evaluation time (evaluate_OOD_detection_method.py).
  folds_summary.csv          per fold: n_train, n_val, malignant fraction of each
  ood_sets.csv               Path, sets  (the red/black/green ink + chart images that exist in the store)
Also asserts that the 5 `val` splits partition the ID pool.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ige_lib import load_ood_membership, store_ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isic-root', default='data/ISIC')
    ap.add_argument('--dataset-seed', type=int, default=0)
    ap.add_argument('--setting', default='setting1')
    ap.add_argument('--k', type=int, default=5)
    args = ap.parse_args()

    from source.config import ISIC as cf
    from source.util.Select_dataset import Dataset_selection_methods
    from source.util.processing_data_utils import get_dataset_selections

    root = Path(args.isic_root)
    frames = [pd.read_csv(root / n) for n in ('train.csv', 'valid.csv', 'test.csv')
              if (root / n).is_file()]
    data = pd.concat(frames)
    lab = data.drop_duplicates('Path').set_index('Path')
    out_dir = root / 'folds'
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, val_sets, pool = [], [], None
    for fold in range(args.k):
        fold_args = SimpleNamespace(setting=args.setting, fold=fold)
        sel = get_dataset_selections(cf, fold_args, args.dataset_seed)
        crit = dict(sel[3])
        crit['k'] = args.k
        ds = Dataset_selection_methods(data.copy(), cf, mode='train').apply_selections(
            class_selections=sel[0], demographic_selections=sel[1],
            dataset_selections=sel[2], train_val_test_split_criteria=crit)
        parts = []
        for split, key in (('train', 'train_df'), ('val', 'validation_df')):
            df = ds[key][['Path', 'class']].copy()
            df['split'] = split
            df['label'] = ['malignant' if lab.loc[p, 'malignant'] == 1 else 'benign'
                           for p in df['Path']]
            parts.append(df[['Path', 'label', 'class', 'split']])
        fold_df = pd.concat(parts, ignore_index=True)
        fold_df.to_csv(out_dir / f'fold_{fold}.csv', index=False)
        tr, va = parts
        val_sets.append(set(va['Path']))
        pool = set(fold_df['Path']) if pool is None else pool
        assert set(fold_df['Path']) == pool, f'fold {fold} covers a different image pool'
        summary.append({'fold': fold, 'n_train': len(tr), 'n_val': len(va),
                        'malignant_frac_train': round((tr['label'] == 'malignant').mean(), 4),
                        'malignant_frac_val': round((va['label'] == 'malignant').mean(), 4)})
        print(summary[-1])

    union = set().union(*val_sets)
    assert union == pool and sum(len(v) for v in val_sets) == len(pool), \
        'validation splits do not partition the ID pool'
    pd.DataFrame(summary).to_csv(out_dir / 'folds_summary.csv', index=False)

    members = load_ood_membership(root)
    rows = [{'Path': p, 'sets': ';'.join(s)} for p, s in sorted(members.items())
            if store_ok(root, p)]
    pd.DataFrame(rows).to_csv(out_dir / 'ood_sets.csv', index=False)
    print(f'ID pool: {len(pool)} images; {args.k} val splits partition it. '
          f'OOD images present in the store: {len(rows)} of {len(members)} listed.')
    print(f'wrote {out_dir}/fold_*.csv, folds_summary.csv, ood_sets.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
