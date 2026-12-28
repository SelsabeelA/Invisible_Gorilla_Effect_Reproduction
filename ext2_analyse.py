#!/usr/bin/env python
"""ext2_analyse.py -- Ext2 results: AUROC per synthetic condition, and RGB vs CIEDE2000 distance.

For each method we use the one setting chosen by ext2_settings.py, compute AUROC (ID test vs one condition) per
fold, and average over folds. Then, over the colour conditions (hue and lightness sweeps, ring width 4), we check how
well each distance to the lesion colour (RGB vs CIEDE2000) tracks AUROC (Spearman), and how much AUROC moves within
the hue sweep (same lightness) vs within the lightness sweep (same hue).

Run from the repo root:
  python ext2_analyse.py --runs outputs/ext2_part1_runs --selected ext2_part1_selected.json --out-dir outputs/ext2_part1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ext2_colours import conditions
from ige_lib import FAMILY, orient_scores
from ige_metrics import auroc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runs', required=True)
    ap.add_argument('--selected', required=True)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    selected = json.loads(Path(args.selected).read_text())
    conds = pd.DataFrame(conditions())
    groups = list(conds['cond']) + ['ink_red', 'ink_black']
    rows = []
    for f in sorted(Path(args.runs).glob('scores_*.npz')):
        z = np.load(f, allow_pickle=False)
        fold = int(f.stem.rsplit('fold', 1)[1])
        names, methods = z['series_name'].tolist(), z['series_method']
        id_s, ood_s = orient_scores(z['id_scores'], z['ood_scores'], methods)
        sets = [s.split(';') for s in z['ood_sets'].tolist()]
        for method, name in selected.items():
            if name not in names:
                continue
            k = names.index(name)
            for g in groups:
                mask = np.array([g in s for s in sets])
                if mask.any():
                    rows.append({'method': method, 'fold': fold, 'group': g, 'auroc': auroc(id_s[k], ood_s[k][mask])})
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(out / 'ext2_auroc_per_fold.csv', index=False)

    summ = per_fold.groupby(['method', 'group'])['auroc'].agg(['mean', 'std', 'count']).reset_index()
    summ = summ.rename(columns={'group': 'cond', 'mean': 'auroc', 'std': 'auroc_sd', 'count': 'folds'})
    summ = summ.merge(conds, on='cond', how='left')
    summ['family'] = summ['method'].map(FAMILY)
    summ.to_csv(out / 'ext2_summary.csv', index=False)

    corr = []
    for method, d in summ.groupby('method'):
        col = d[d['sweep'].isin(['hue', 'lightness'])]
        hue, light = d[d['sweep'] == 'hue'], d[d['sweep'] == 'lightness']
        size = d.set_index('cond')['auroc']
        corr.append({'method': method, 'family': FAMILY.get(method, ''), 'n_colours': len(col),
                     'rho_dE2000': col['auroc'].corr(col['dE2000'], method='spearman'),
                     'rho_dRGB': col['auroc'].corr(col['dRGB'], method='spearman'),
                     'rho_dE2000_hue_only': hue['auroc'].corr(hue['dE2000'], method='spearman'),
                     'rho_dE2000_lightness_only': light['auroc'].corr(light['dE2000'], method='spearman'),
                     'auroc_range_hue': hue['auroc'].max() - hue['auroc'].min(),
                     'auroc_range_lightness': light['auroc'].max() - light['auroc'].min(),
                     'lesion_w2_w4_w8': '/'.join(f"{size.get(f'syn_lesion_w{w}', np.nan):.3f}" for w in (2, 4, 8)),
                     'black_w2_w4_w8': '/'.join(f"{size.get(f'syn_black_w{w}', np.nan):.3f}" for w in (2, 4, 8)),
                     'ink_red': size.get('ink_red', np.nan), 'ink_black': size.get('ink_black', np.nan)})
    corr = pd.DataFrame(corr)
    corr.to_csv(out / 'ext2_correlations.csv', index=False)

    pd.set_option('display.width', 220)
    print(corr.round(3).to_string(index=False))
    print('\nmean per family:')
    print(corr.groupby('family')[['rho_dE2000', 'rho_dRGB', 'auroc_range_hue', 'auroc_range_lightness']].mean().round(3))
    print(f'\nwrote {out}/ext2_summary.csv, ext2_correlations.csv, ext2_auroc_per_fold.csv')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
