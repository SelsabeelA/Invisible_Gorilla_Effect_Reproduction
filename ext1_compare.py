#!/usr/bin/env python
"""ext1_compare.py -- Ext1: scratch (Part I) vs ImageNet-pretrained models, fold by fold (CPU only).

Both sets use the same 5 folds, so every pretrained model has a scratch partner trained on the same split.
For each method we take the red-vs-black ink gap per fold from results_partI.csv (paper-style setting,
chosen separately for each model set by aggregate_results.py, i.e. the same protocol for both) and compare
them. ID accuracy comes from id_metrics.csv. If both folders also have pooled_gap_summary.csv (made by
pooled_gap.py), the paper-style pooled Delta is added too.

Run from the repo root after aggregate_results.py (and optionally pooled_gap.py) on both sets:
  python ext1_compare.py --scratch outputs/part1_all --pretrained outputs/ext1 --out-dir outputs/ext1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from aggregate_results import DISPLAY
from ige_lib import FAMILY

FAMILY_BY_NAME = {v: FAMILY.get(k, '') for k, v in DISPLAY.items()}


def fold_gaps(folder: Path) -> pd.DataFrame:
    r = pd.read_csv(folder / 'results_partI.csv')
    r = r[r['artefact'] == 'ink']
    w = r.pivot_table(index=['method', 'fold'], columns='similar/dissimilar', values='AUROC').reset_index()
    w['gap_pp'] = 100 * (w['similar'] - w['dissimilar'])
    return w.rename(columns={'similar': 'auroc_red', 'dissimilar': 'auroc_black'})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--scratch', default='outputs/part1')
    ap.add_argument('--pretrained', default='outputs/ext1')
    ap.add_argument('--out-dir', default='outputs/ext1')
    args = ap.parse_args()
    s_dir, p_dir, out = Path(args.scratch), Path(args.pretrained), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    both = fold_gaps(s_dir).merge(fold_gaps(p_dir), on=['method', 'fold'], suffixes=('_scratch', '_pretrained'))
    both['gap_change_pp'] = both['gap_pp_pretrained'] - both['gap_pp_scratch']
    both.to_csv(out / 'ext1_vs_scratch_per_fold.csv', index=False)

    g = both.groupby('method')
    summary = pd.DataFrame({
        'family': [FAMILY_BY_NAME.get(m, '') for m in g.groups],
        'folds': g.size(),
        'auroc_red_scratch': g['auroc_red_scratch'].mean(), 'auroc_red_pretrained': g['auroc_red_pretrained'].mean(),
        'auroc_black_scratch': g['auroc_black_scratch'].mean(), 'auroc_black_pretrained': g['auroc_black_pretrained'].mean(),
        'gap_scratch_pp': g['gap_pp_scratch'].mean(), 'gap_pretrained_pp': g['gap_pp_pretrained'].mean(),
        'gap_change_pp': g['gap_change_pp'].mean(), 'gap_change_sd_pp': g['gap_change_pp'].std(),
        'folds_gap_smaller': g['gap_change_pp'].apply(lambda x: int((x < 0).sum())),
        'folds_gap_positive_pretrained': g['gap_pp_pretrained'].apply(lambda x: int((x > 0).sum())),
    }).reset_index()

    pooled = [d / 'pooled_gap_summary.csv' for d in (s_dir, p_dir)]
    if all(f.is_file() for f in pooled):
        ds = [pd.read_csv(f)[['method', 'delta_pp']] for f in pooled]
        d = ds[0].merge(ds[1], on='method', suffixes=('_scratch', '_pretrained'))
        summary = summary.merge(d.rename(columns={'delta_pp_scratch': 'pooled_delta_scratch_pp',
                                                  'delta_pp_pretrained': 'pooled_delta_pretrained_pp'}),
                                on='method', how='left')
    summary.to_csv(out / 'ext1_vs_scratch.csv', index=False)

    ids = []
    for name, d in (('scratch', s_dir), ('pretrained', p_dir)):
        m = pd.read_csv(d / 'id_metrics.csv')
        m = m[~m['tag'].astype(str).str.startswith('bp4')]
        ids.append(m[['fold', 'accuracy', 'balanced_accuracy', 'auc_malignant']].assign(model=name))
    ids = pd.concat(ids)
    ids.to_csv(out / 'ext1_id_metrics.csv', index=False)

    pd.set_option('display.width', 200)
    print(summary.round(3).to_string(index=False))
    print('\nmean per family (pp):')
    print(summary.groupby('family')[['gap_scratch_pp', 'gap_pretrained_pp', 'gap_change_pp']].mean().round(1))
    print('\nID task, mean over folds:')
    print(ids.groupby('model')[['accuracy', 'balanced_accuracy', 'auc_malignant']].mean().round(3))
    print(f'\nwrote {out}/ext1_vs_scratch.csv, ext1_vs_scratch_per_fold.csv, ext1_id_metrics.csv')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
