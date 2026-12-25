#!/usr/bin/env python
"""pooled_gap.py -- gaps with the paper's colour groups (pooled), for ink and colour charts.

The paper's Table 2 pools colours: ink similar = red, dissimilar = green + purple + black; colour
charts similar = red + orange + yellow, dissimilar = green + blue + black + grey. Its Delta column is
the mean of the ink gap and the chart gap. Our main tables use red vs black ink and red vs blue charts.
This script recomputes the paper-style gaps (best setting per method and OOD group, chosen on the mean
AUROC over folds, as in aggregate_results.py) with the pooled groups, plus Delta, next to the paper.

An image listed under both a similar and a dissimilar colour is left out of both pooled groups.
Purple ink and the extra chart colours are only in score files made after they were added to
ige_lib.OOD_SETS (notebook 07); with older files the script says which groups are incomplete.

Run from the repo root (CPU, no GPU needed):
  python pooled_gap.py --inputs outputs/part1_runs_purple --out-dir outputs/part1 --paper-csv paper_table2.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate_results import DISPLAY, Run, best_skey, mean_auroc, per_fold, pp, run_metrics
from ige_lib import FAMILY

GROUPS = {  # name: (similar colours, dissimilar colours) -- or a single set for the unpooled ones
    'ink_red': ['ink_red'], 'ink_black': ['ink_black'],
    'ink_dis_pooled': ['ink_black', 'ink_green', 'ink_purple'],
    'chart_red': ['chart_red'], 'chart_blue': ['chart_blue'],
    'chart_sim_pooled': ['chart_red', 'chart_orange', 'chart_yellow'],
    'chart_dis_pooled': ['chart_green', 'chart_blue', 'chart_black', 'chart_white'],
}
SIM_COLOURS = {'ink_red', 'chart_red', 'chart_orange', 'chart_yellow'}
DIS_COLOURS = {'ink_black', 'ink_green', 'ink_purple', 'chart_green', 'chart_blue', 'chart_black',
               'chart_white'}
GAPS = {  # gap name: (similar group, dissimilar group)
    'ink_black': ('ink_red', 'ink_black'),
    'ink_pooled': ('ink_red', 'ink_dis_pooled'),
    'chart_red_blue': ('chart_red', 'chart_blue'),
    'chart_pooled': ('chart_sim_pooled', 'chart_dis_pooled'),
}
# Delta(sim. - diss.) column of the paper's Table 2 (ink and chart gaps averaged), our 10 methods
PAPER_DELTA = {'MCP': 1.59, 'ODIN': 1.56, 'ReAct': 2.40, 'ViM': 0.96, 'SHE': 1.23, 'GradNorm': 3.47,
               'Mahalanobis': 7.33, 'KNN': 8.15, 'FeatureNorm': 13.24, 'GRAM': 4.95}


def set_masks(run: Run) -> None:
    sets = [set(s.split(';')) for s in run.z['ood_sets']]
    masks = {}
    for g, cols in GROUPS.items():
        pooled = g.endswith('_pooled')
        other = DIS_COLOURS if g.startswith(('ink_red', 'chart_sim')) else SIM_COLOURS
        masks[g] = np.array([bool(s & set(cols)) and not (pooled and s & other) for s in sets])
    run.masks = masks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--out-dir', default='outputs/part1')
    ap.add_argument('--paper-csv', default=None)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    runs = sorted([Run(f) for d in args.inputs for f in sorted(Path(d).glob('scores_*.npz')) if 'bp4' not in f.name],
                  key=lambda r: r.fold)
    if not runs:
        print('no scores_fold*.npz in', args.inputs)
        return 1
    for r in runs:
        set_masks(r)
    present = {c for r in runs for s in r.z['ood_sets'] for c in s.split(';')}
    missing = sorted((SIM_COLOURS | DIS_COLOURS) - present)
    sizes = {g: int(m.sum()) for g, m in runs[0].masks.items()}
    print(f'folds: {[r.fold for r in runs]} | images per group: {sizes}')
    if missing:
        print(f'WARNING: no images for {missing} in these score files; pooled groups are incomplete')

    md = pd.concat([run_metrics(r) for r in runs], ignore_index=True)
    mean_df = mean_auroc(md)
    rows = []
    for m in [m for m in DISPLAY if m in set(md['method'])]:
        row = {'method': DISPLAY[m], 'family': FAMILY.get(m, '')}
        for gap, (gs, gd) in GAPS.items():
            ks, kd = best_skey(mean_df, m, gs), best_skey(mean_df, m, gd)
            if ks is None or kd is None:
                continue
            a_s, a_d = per_fold(md, ks, gs), per_fold(md, kd, gd)
            row.update({f'auroc_{gs}': a_s.mean(), f'auroc_{gd}': a_d.mean(),
                        f'gap_{gap}_pp': pp(a_s.mean() - a_d.mean()),
                        f'gap_{gap}_positive_folds': int(((a_s - a_d) > 0).sum())})
        if 'gap_ink_pooled_pp' in row and 'gap_chart_pooled_pp' in row:
            row['delta_pp'] = (row['gap_ink_pooled_pp'] + row['gap_chart_pooled_pp']) / 2
        row['paper_delta_pp'] = PAPER_DELTA.get(DISPLAY[m], np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df['missing_colours'] = ';'.join(missing)

    if args.paper_csv and Path(args.paper_csv).is_file():
        # paper_table2.csv keeps the paper's pooled 'Dissimilar' ink column under ood_set ink_black
        pc = pd.read_csv(args.paper_csv, encoding='utf-8-sig')
        piv = pc.pivot_table(index='method', columns='ood_set', values='paper_auroc')
        df['paper_auroc_ink_red'] = df['method'].map(piv['ink_red'])
        df['paper_auroc_ink_dissimilar'] = df['method'].map(piv['ink_black'])
        df['paper_gap_ink_pp'] = pp(df['paper_auroc_ink_red'] - df['paper_auroc_ink_dissimilar'])

    df.to_csv(out / 'pooled_gap_summary.csv', index=False)
    gap_cols = [c for c in df.columns if c.startswith(('gap_', 'delta', 'paper_delta', 'paper_gap'))
                and not c.endswith('positive_folds')]
    fam = df.groupby('family')[gap_cols].mean()
    fam.to_csv(out / 'pooled_gap_h2.csv')
    print(df[['method'] + gap_cols].round(1).to_string(index=False))
    print('\nmean per family (pp); the paper reports 7.1 (feature) vs 1.5 (confidence) over all its methods:')
    print(fam.round(1).to_string())
    print(f'wrote {out / "pooled_gap_summary.csv"} and {out / "pooled_gap_h2.csv"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
