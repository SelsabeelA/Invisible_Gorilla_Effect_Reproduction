#!/usr/bin/env python
"""run_mvtec_all.py -- train + evaluate + push every (object, repeat, fold) model, resumable.

For each model (repeat-major order, so a partial run still gives complete repeats):
    run_mvtec_training.py  ->  push (checkpoint to a GitHub Release)  ->  mvtec_eval.py  ->  push
Models whose scores file already exists in --out-dir or in the repo (outputs/mvtec_runs on the branch) are skipped,
so a restarted or parallel notebook never repeats work. A --max-hours budget stops cleanly between models.

Run from the repo root:
    python run_mvtec_all.py --objects pill --repeats 0 1 --folds 0 1 2 3 4 [--epochs 600] [--out-dir /kaggle/working/out]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from run_mvtec_training import SETTING, seed_for, tag_for

REPO_RUNS = Path('outputs/mvtec_runs')


def sh(argv) -> int:
    print('$', ' '.join(map(str, argv)), flush=True)
    return subprocess.run([sys.executable, *map(str, argv)]).returncode


def push(out: Path, args, msg: str) -> None:
    sh(['push_results.py', '--out-dir', out, '--branch', args.branch, '--dest', 'outputs/mvtec_runs',
        '--release-tag', args.release_tag, '--message', msg])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--objects', nargs='+', default=['pill', 'metal_nut'], choices=sorted(SETTING))
    ap.add_argument('--repeats', nargs='+', type=int, default=[0])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=600)
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--branch', default='mvtec')
    ap.add_argument('--release-tag', default='mvtec-models')
    ap.add_argument('--max-hours', type=float, default=10.0)
    ap.add_argument('--no-push', action='store_true')
    ap.add_argument('--eval-minutes', type=float, default=60)
    args = ap.parse_args()
    out = Path(args.out_dir)
    t0 = time.time()
    done, failed = [], []

    for rep in args.repeats:
        for obj in args.objects:
            for fold in args.folds:
                tag = tag_for(obj, rep, fold)
                if (out / f'scores_{tag}.npz').is_file() or (REPO_RUNS / f'scores_{tag}.npz').is_file():
                    print(f'[skip] {tag}: scores already exist', flush=True)
                    continue
                if (time.time() - t0) / 3600 > args.max_hours:
                    print(f'TIME BUDGET {args.max_hours} h reached before {tag}; stopping cleanly', flush=True)
                    print('done:', done, '| failed:', failed)
                    return 0
                print(f'\n===== {tag} (seed {seed_for(obj, rep, fold)}) =====', flush=True)
                rc = sh(['run_mvtec_training.py', '--object', obj, '--fold', fold, '--repeat', rep,
                         '--epochs', args.epochs, '--out-dir', out])
                if rc != 0:
                    failed.append(tag)
                    continue
                if not args.no_push:
                    push(out, args, f'MVTec model {tag}')
                rc = sh(['mvtec_eval.py', '--object', obj, '--fold', fold, '--repeat', rep, '--epochs', args.epochs,
                         '--out-dir', out, '--max-minutes', args.eval_minutes])
                if rc != 0:
                    failed.append(tag + ' (eval)')
                else:
                    done.append(tag)
                if not args.no_push:
                    push(out, args, f'MVTec results {tag}')
    print('\nALL DONE. finished:', done, '| failed:', failed)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
