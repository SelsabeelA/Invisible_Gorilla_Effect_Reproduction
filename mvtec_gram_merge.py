#!/usr/bin/env python
"""mvtec_gram_merge.py -- put the re-run GRAM scores into a copy of the MVTec score files (CPU only).

The released GRAM.py never passes num_classes to calculate_total_deviations, so it scored against the first
two classes only (pill has 5, metal nut 4). After fixing that, only GRAM was re-run on the saved MVTec models
(notebook 13). This script takes every scores_/meta_mvtec_*.json pair in --orig, drops the old GRAM series and
adds the new GRAM series from --gram. By default it writes back into outputs/mvtec_runs, so the fixed GRAM becomes the
main result; the old summary is kept in outputs/mvtec_as_released/ and the old score files in git history.

  python mvtec_gram_merge.py --gram outputs/mvtec_runs_gram/out_gram
  python aggregate_mvtec.py --inputs outputs/mvtec_runs --out-dir outputs/mvtec --bootstrap 1000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SERIES_KEYS = ('series_method', 'series_config', 'series_name', 'id_scores', 'ood_scores')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig', default='outputs/mvtec_runs')
    ap.add_argument('--gram', default='outputs/mvtec_runs_gram/out_gram')
    ap.add_argument('--out', default='outputs/mvtec_runs')
    args = ap.parse_args()
    orig, gram, out = Path(args.orig), Path(args.gram), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n_done = 0
    for mp in sorted(orig.glob('meta_mvtec_*.json')):
        tag = mp.stem[len('meta_'):]
        z = dict(np.load(orig / f'scores_{tag}.npz', allow_pickle=False))
        gp = gram / f'scores_{tag}.npz'
        if not gp.is_file():
            print(f'{tag}: no re-run GRAM scores, skipped')
            continue
        g = dict(np.load(gp, allow_pickle=False))
        for k in ('id_paths', 'ood_paths', 'ood_sets', 'id_target'):
            if not np.array_equal(z[k], g[k]):
                raise SystemExit(f'{tag}: {k} differs between the original and the GRAM re-run')
        keep = z['series_method'] != 'GRAM'
        new = g['series_method'] == 'GRAM'
        if not new.any():
            print(f'{tag}: the GRAM re-run has no GRAM series (see its failures file), kept without GRAM')
        for k in SERIES_KEYS:
            z[k] = np.concatenate([z[k][keep], g[k][new]])
        z['series_id'] = np.arange(len(z['series_method']))
        np.savez_compressed(out / f'scores_{tag}.npz', **z)

        meta = json.loads(mp.read_text())
        meta.update({'n_series': int(len(z['series_method'])), 'gram_fix': 'num_classes passed (mvtec_gram_merge.py)',
                     'n_gram_series': int(new.sum())})
        (out / f'meta_{tag}.json').write_text(json.dumps(meta, indent=2))
        # failures file: drop the old GRAM rows, add any GRAM failures from the re-run
        rows = []
        for src, keep_gram in ((orig / f'failures_{tag}.csv', False), (gram / f'failures_{tag}.csv', True)):
            if src.is_file() and src.stat().st_size:
                d = pd.read_csv(src)
                rows.append(d[(d['method'] == 'GRAM') == keep_gram])
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(out / f'failures_{tag}.csv', index=False)
        print(f'{tag}: {int((~keep).sum())} old GRAM series replaced by {int(new.sum())} new')
        n_done += 1
    print(f'merged {n_done} models -> {out}')
    return 0 if n_done else 1


if __name__ == '__main__':
    raise SystemExit(main())
