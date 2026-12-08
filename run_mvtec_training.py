#!/usr/bin/env python
"""run_mvtec_training.py -- train ONE MVTec model (object x repeat x fold) with the authors' training.py.

Same recipe as Part I (ResNet-18 from scratch, He init, AdamW lr 1e-4, weight decay 0.01 passed explicitly,
batch 256, MultiStepLR) but with the repo's MVTec default of 600 epochs: the training sets are tiny
(a few hundred 224px images), so the paper's full schedule is cheap here (IGE_EPOCHS overrides).

  pill       -> --setting setting1 (classes good, contamination, crack, faulty_imprint, scratch)
  metal_nut  -> --setting setting2 (classes good, bent, flip, scratch)

The k-fold split is the repo's own (config: k=5, --fold F, --dataset_seed R = the "repeat"); the paper uses
5 repeats x 5 folds = 25 models per object. Seeds are unique across the registry: 300 (pill) / 400 (metal nut)
+ 10*repeat + fold, so they never collide with the ISIC seeds (100-104, 200).

Outputs under --out-dir: models/ResNet18_MVTec-<seed>.pth, models/model_row_<seed>.csv, train_<tag>.log,
train_summary_<tag>.json  (same layout as run_fold_training.py, so push_results.py publishes them unchanged).

Run from the repo root:  python run_mvtec_training.py --object pill --fold 0 [--repeat 0] [--epochs 600]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from run_fold_training import REGISTRY, drop_registry_rows, parse_val_curve

SETTING = {'pill': 'setting1', 'metal_nut': 'setting2'}
SEED_BASE = {'pill': 300, 'metal_nut': 400}


def seed_for(obj: str, repeat: int, fold: int) -> int:
    return SEED_BASE[obj] + 10 * repeat + fold


def tag_for(obj: str, repeat: int, fold: int) -> str:
    return f'mvtec_{obj}_r{repeat}_f{fold}'


def ckpt_path(seed: int) -> Path:
    return Path('outputs/saved_models/MVTec') / f'ResNet18_MVTec-{seed}.pth'


def run_training(args, seed: int, batch: int, log_path: Path):
    env = dict(os.environ, IGE_EPOCHS=str(args.epochs))
    env.setdefault('IGE_NUM_WORKERS', str(args.workers))
    cmd = [sys.executable, 'training.py', '--dataset', 'MVTec', '--setting', SETTING[args.object],
           '--net_type', 'ResNet18', '--seed', str(seed), '--dataset_seed', str(args.repeat),
           '--fold', str(args.fold), '--optimiser', 'AdamW', '--lr', str(args.lr),
           '--weight_decay', str(args.weight_decay), '--batch_size', str(batch),
           '--scheduler', args.scheduler, '--save_path', 'outputs/saved_models']
    print('RUN:', ' '.join(cmd), f'(IGE_EPOCHS={args.epochs})', flush=True)
    tail = []
    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', bufsize=1)
        n_val = 0
        for line in proc.stdout:
            log.write(line)
            tail = (tail + [line])[-60:]
            if 'Validation' in line:
                n_val += 1
            # 600 epochs: print only every 50th validation line plus anything that looks like an error
            if ('Validation' in line and n_val % 50 == 0) or 'Error' in line or 'Traceback' in line:
                print(line.rstrip(), flush=True)
        proc.wait()
    return proc.returncode, ''.join(tail)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--object', choices=sorted(SETTING), required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--repeat', type=int, default=0, help='dataset_seed: which repeat of the 5-fold split')
    ap.add_argument('--epochs', type=int, default=600)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--scheduler', default='MultiStepLR')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out-dir', default='out')
    args = ap.parse_args()
    seed, tag = seed_for(args.object, args.repeat, args.fold), tag_for(args.object, args.repeat, args.fold)

    out = Path(args.out_dir)
    (out / 'models').mkdir(parents=True, exist_ok=True)
    log_path = out / f'train_{tag}.log'
    summary = {'tag': tag, 'object': args.object, 'fold': args.fold, 'repeat': args.repeat, 'seed': seed,
               'epochs': args.epochs, 'setting': SETTING[args.object], 'lr': args.lr,
               'weight_decay': args.weight_decay, 'optimiser': 'AdamW', 'scheduler': args.scheduler}

    if ckpt_path(seed).is_file():
        print(f'checkpoint {ckpt_path(seed)} already exists -> skipping training')
        summary['skipped_existing'] = True
    else:
        batch, t0 = args.batch_size, time.time()
        code, tail = run_training(args, seed, batch, log_path)
        if code != 0 and re.search(r'out of memory', tail, re.I) and batch > 16:
            batch //= 2
            print(f'CUDA OOM -> retrying once with batch {batch}', flush=True)
            drop_registry_rows(seed)
            code, tail = run_training(args, seed, batch, log_path)
        summary['seconds'], summary['batch_size'] = round(time.time() - t0, 1), batch
        if code != 0 or not ckpt_path(seed).is_file():
            print('TRAINING FAILED; last log lines:\n' + tail)
            summary['failed'] = True
            (out / f'train_summary_{tag}.json').write_text(json.dumps(summary, indent=2))
            return 1
        curve = parse_val_curve(log_path)
        summary['val_curve'] = curve
        if curve:
            summary['final_val_acc'] = curve[-1]['val_acc']
            summary['sec_per_epoch'] = round(summary['seconds'] / max(len(curve), 1), 2)
            print(f'{tag}: final val acc {curve[-1]["val_acc"]:.2f}% after {len(curve)} epochs '
                  f'({summary["sec_per_epoch"]} s/epoch)', flush=True)

    shutil.copy2(ckpt_path(seed), out / 'models' / ckpt_path(seed).name)
    reg = pd.read_csv(REGISTRY, quotechar='"')
    reg[reg['Seed'] == seed].to_csv(out / 'models' / f'model_row_{seed}.csv', index=False)
    (out / f'train_summary_{tag}.json').write_text(json.dumps(summary, indent=2))
    print(f'packaged model + registry row into {out / "models"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
