#!/usr/bin/env python
"""extra_checks.py -- extra Part I numbers from the saved results (CPU only).

0. AURC and FPR@TPR80: the proposal lists them next to AUROC. They are already in results_partI.csv (paper-style
   settings); here we just average them over the 5 folds per method and ink colour (aurc_fpr_summary.csv).

1. Red-ink collection: 12 of the 23 red-ink images come from one small collection
   ('Melanoma and Nevus Dermoscopy Images with Confirmed Histopathological Diagnosis') that has only
   3 clean images in training. Part of the red-vs-black gap could be 'unfamiliar collection' rather
   than ink colour. We recompute the gap with red ink from the other collections only.
2. Duplicate IDs: the authors' training list has the same ISIC image under two folders (e.g. 2016 and
   UDA), so a few images end up in both train and the ID test set of a fold. We drop those ID test
   images and recompute the gap.

Both use the paper-style settings already chosen by aggregate_results.py (gap_summary.csv), so only the
image sets change, not the settings.

Run from the repo root:
  python extra_checks.py --inputs outputs/part1_runs --gap-summary outputs/part1/gap_summary.csv --out-dir outputs/part1

Scores go through aggregate_results.Run, so the ViM sign fix is applied here too.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate_results import DISPLAY, Run, pp, skey_index
from ige_lib import FAMILY
from ige_metrics import auroc

RED_COLLECTION = 'smaller_datasets/Melanoma and Nevus Dermoscopy Images with Confirmed Histopathological Diagnosis/'


def stem(p: str) -> str:
    return Path(p).stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', default='outputs/part1_runs')
    ap.add_argument('--gap-summary', default='outputs/part1/gap_summary.csv')
    ap.add_argument('--folds-dir', default='data/ISIC/folds')
    ap.add_argument('--out-dir', default='outputs/part1')
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 0. AURC / FPR@TPR80 at the paper-style settings (lower is better for both)
    res = pd.read_csv(Path(args.gap_summary).parent / 'results_partI.csv')
    af = (res.groupby(['method', 'ood_set'])[['AUROC', 'AURC', 'FPR@TPR80']].mean().unstack('ood_set'))
    af.columns = [f'{m}_{o}' for m, o in af.columns]
    af = af.reset_index()
    af['family'] = af['method'].map({v: FAMILY.get(k, '') for k, v in DISPLAY.items()})
    af.to_csv(out / 'aurc_fpr_summary.csv', index=False)
    print(af.round(3).to_string(index=False), '\n')

    runs = sorted([Run(f) for f in Path(args.inputs).glob('scores_fold*.npz')], key=lambda r: r.fold)
    gs = pd.read_csv(args.gap_summary)
    name_of = {v: k for k, v in DISPLAY.items()}

    rows = []
    for g in gs.itertuples():
        m = name_of[g.method]
        per = {k: [] for k in ('red_all', 'red_other', 'black', 'red_all_dedup', 'black_dedup')}
        for r in runs:
            i_s, i_d = skey_index(r, g.setting_similar), skey_index(r, g.setting_dissimilar)
            red, black = r.masks['ink_red'], r.masks['ink_black']
            other = red & ~np.char.startswith(r.z['ood_paths'].astype(str), RED_COLLECTION)

            # ID test images whose ISIC id is also in this fold's training split
            fold = pd.read_csv(Path(args.folds_dir) / f'fold_{r.fold}.csv')
            train_stems = set(fold.loc[fold['split'] == 'train', 'Path'].map(stem))
            keep = np.array([stem(p) not in train_stems for p in r.z['id_paths']])

            ids_s, ood_s = r.z['id_scores'][i_s], r.z['ood_scores'][i_s]
            ids_d, ood_d = r.z['id_scores'][i_d], r.z['ood_scores'][i_d]
            per['red_all'].append(auroc(ids_s, ood_s[red]))
            per['red_other'].append(auroc(ids_s, ood_s[other]))
            per['black'].append(auroc(ids_d, ood_d[black]))
            per['red_all_dedup'].append(auroc(ids_s[keep], ood_s[red]))
            per['black_dedup'].append(auroc(ids_d[keep], ood_d[black]))
            if g.Index == 0:
                print(f'fold {r.fold}: red {red.sum()} (other collections {other.sum()}), '
                      f'ID test {len(keep)}, also in train {int((~keep).sum())}')
        p = {k: np.array(v) for k, v in per.items()}
        rows.append({'method': g.method, 'family': FAMILY.get(m, ''),
                     'gap_pp': pp(p['red_all'].mean() - p['black'].mean()),
                     'gap_red_other_collections_pp': pp(p['red_other'].mean() - p['black'].mean()),
                     'red_other_positive_folds': int((p['red_other'] - p['black'] > 0).sum()),
                     'gap_without_duplicate_ids_pp': pp(p['red_all_dedup'].mean() - p['black_dedup'].mean()),
                     'n_red_other': int(other.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'extra_checks.csv', index=False)
    print(df.round(1).to_string(index=False))
    print('\nmean per family (pp):')
    print(df.groupby('family')[['gap_pp', 'gap_red_other_collections_pp',
                                'gap_without_duplicate_ids_pp']].mean().round(1).to_string())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
