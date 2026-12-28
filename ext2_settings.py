#!/usr/bin/env python
"""ext2_settings.py -- pick one setting per method for Ext2, from the real-ink results.

For each method we take the setting with the best mean AUROC over red and black ink (averaged over the 5 folds)
in per_series_metrics.csv, so every Ext2 condition is scored with the same setting. Writes the evaluation grid
for run_ood_eval.py (--grid-json) and the chosen series names.

Run from the repo root:  python ext2_settings.py --results outputs/part1_full --out ext2_part1
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def flags(config: str) -> dict:
    if config == 'default':
        return {}
    return {'--' + k: v for k, v in (kv.split('=', 1) for kv in config.split())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True, help='prefix for <out>_grid.json and <out>_selected.json')
    args = ap.parse_args()

    p = pd.read_csv(Path(args.results) / 'per_series_metrics.csv')
    p = p[p['ood_set'].isin(['ink_red', 'ink_black'])]
    score = p.groupby(['method', 'skey', 'config', 'name'])['auroc'].mean().reset_index()
    best = score.loc[score.groupby('method')['auroc'].idxmax()]
    grid = [[m, flags(c)] for m, c in dict.fromkeys(zip(best['method'], best['config']))]
    Path(f'{args.out}_grid.json').write_text(json.dumps(grid, indent=1))
    Path(f'{args.out}_selected.json').write_text(json.dumps(dict(zip(best['method'], best['name'])), indent=1))
    print(best[['method', 'name', 'auroc']].to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
