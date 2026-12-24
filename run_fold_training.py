#!/usr/bin/env python
"""run_fold_training.py -- train ONE fold with the approved Part I recipe, then package the model.

Recipe (README deviations list): ResNet-18 from scratch (He init), AdamW lr 1e-4, weight decay 0.01
passed explicitly on the CLI (the config's weight_decay is not read by the optimiser), batch 256
(halved once automatically on CUDA OOM), 30 epochs (documented reduction from the repo default 600),
`--dataset_seed 0` for every fold, `--seed 100+fold`, last-epoch checkpoint. Epochs are set through
the IGE_EPOCHS environment variable read by source/config/ISIC.py.

With --pretrained (Ext1) the run goes through train_pretrained.py instead, which is training.py with
ImageNet starting weights; everything else is the same. Use another --seed then (we use 300 + fold) so
the checkpoint does not clash with the Part I models.

Idempotent: if the checkpoint for this seed already exists the training step is skipped.
Outputs under --out-dir: models/ResNet18_ISIC-<seed>.pth, models/model_row_<seed>.csv (the registry
row needed by load_net), train_<tag>.log, train_summary_<tag>.json.

Run from the repo root:  python run_fold_training.py --fold 0 [--epochs 30] [--out-dir out]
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

REGISTRY = Path('outputs/saved_models/model_list.csv')


def ckpt_path(seed: int) -> Path:
    return Path('outputs/saved_models/ISIC') / f'ResNet18_ISIC-{seed}.pth'


def drop_registry_rows(seed: int) -> None:
    if not REGISTRY.is_file():
        return
    df = pd.read_csv(REGISTRY, quotechar='"')
    keep = df[df['Seed'] != seed]
    if len(keep) != len(df):
        keep.to_csv(REGISTRY, index=False, quoting=1)   # quote everything, like the authors' file


def run_training(args, batch: int, log_path: Path):
    env = dict(os.environ, IGE_EPOCHS=str(args.epochs))
    env.setdefault('IGE_NUM_WORKERS', str(args.workers))
    script = 'train_pretrained.py' if args.pretrained else 'training.py'
    cmd = [sys.executable, script, '--dataset', 'ISIC', '--setting', 'setting1',
           '--net_type', 'ResNet18', '--seed', str(args.seed), '--dataset_seed', str(args.dataset_seed),
           '--fold', str(args.fold), '--optimiser', 'AdamW', '--lr', str(args.lr),
           '--weight_decay', str(args.weight_decay), '--batch_size', str(batch),
           '--scheduler', args.scheduler, '--save_path', 'outputs/saved_models']
    print('RUN:', ' '.join(cmd), f'(IGE_EPOCHS={args.epochs})', flush=True)
    tail = []
    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in proc.stdout:
            log.write(line)
            tail.append(line)
            tail = tail[-60:]
            if 'Validation' in line or 'Elapsed' in line or 'Training Epoch' in line or 'Error' in line:
                print(line.rstrip(), flush=True)
        proc.wait()
    return proc.returncode, ''.join(tail)


def parse_val_curve(log_path: Path) -> list:
    pat = re.compile(r'Validation\s+Loss:\s*([-0-9.eE+]+)\s+Acc@1:\s*([-0-9.eE+]+)%')
    return [{'epoch': i + 1, 'val_loss': float(m.group(1)), 'val_acc': float(m.group(2))}
            for i, m in enumerate(pat.finditer(log_path.read_text(encoding='utf-8', errors='replace')))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--seed', type=int, default=None, help='default 100 + fold')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--scheduler', default='MultiStepLR')
    ap.add_argument('--dataset-seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--tag', default=None, help='file tag (default fold<k>)')
    ap.add_argument('--pretrained', action='store_true', help='start from ImageNet weights (Ext1)')
    args = ap.parse_args()
    args.seed = 100 + args.fold if args.seed is None else args.seed
    tag = args.tag or f'fold{args.fold}'

    out = Path(args.out_dir)
    (out / 'models').mkdir(parents=True, exist_ok=True)
    log_path = out / f'train_{tag}.log'
    summary = {'tag': tag, 'fold': args.fold, 'seed': args.seed, 'epochs': args.epochs,
               'dataset_seed': args.dataset_seed, 'lr': args.lr, 'weight_decay': args.weight_decay,
               'optimiser': 'AdamW', 'scheduler': args.scheduler, 'pretrained': args.pretrained}

    if ckpt_path(args.seed).is_file():
        print(f'checkpoint {ckpt_path(args.seed)} already exists -> skipping training')
        summary['skipped_existing'] = True
    else:
        batch = args.batch_size
        t0 = time.time()
        code, tail = run_training(args, batch, log_path)
        if code != 0 and re.search(r'out of memory', tail, re.I) and batch > 16:
            batch //= 2
            print(f'CUDA OOM -> retrying once with batch {batch}', flush=True)
            drop_registry_rows(args.seed)
            code, tail = run_training(args, batch, log_path)
        summary['seconds'] = round(time.time() - t0, 1)
        summary['batch_size'] = batch
        if code != 0 or not ckpt_path(args.seed).is_file():
            print('TRAINING FAILED; last log lines:\n' + tail)
            summary['failed'] = True
            (out / f'train_summary_{tag}.json').write_text(json.dumps(summary, indent=2))
            return 1
        curve = parse_val_curve(log_path)
        summary['val_curve'] = curve
        if curve:
            summary['final_val_acc'] = curve[-1]['val_acc']
            summary['sec_per_epoch'] = round(summary['seconds'] / max(len(curve), 1), 1)
            print(f'final val acc {curve[-1]["val_acc"]:.2f}% after {len(curve)} epochs '
                  f'({summary["sec_per_epoch"]} s/epoch)')

    shutil.copy2(ckpt_path(args.seed), out / 'models' / ckpt_path(args.seed).name)
    reg = pd.read_csv(REGISTRY, quotechar='"')
    reg[reg['Seed'] == args.seed].to_csv(out / 'models' / f'model_row_{args.seed}.csv', index=False)
    (out / f'train_summary_{tag}.json').write_text(json.dumps(summary, indent=2))
    print(f'packaged model + registry row into {out / "models"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
