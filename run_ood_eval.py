#!/usr/bin/env python
"""run_ood_eval.py -- evaluate a trained fold on ALL OOD groups and ALL sweep settings in one process.

Why not call evaluate_OOD_detection_method.py in a shell loop (as the pilot notebook did)?
  * loaders and the model are built once, not 100 times;
  * every OOD group (red / black / green ink, red / blue colour charts) is scored in ONE OOD loader and
    split by image path afterwards -- post-hoc scores are per image, so the split costs nothing;
  * `--mahalanobis_module all` scores every layer in a single pass (feeds BP3's per-layer gaps);
  * it saves the raw per-image scores, so AUROC, AURC, FPR@TPR80, bootstrap CIs and every best-setting
    protocol (paper-style / BP1) are computed offline by aggregate_results.py without a GPU.

The repo's own functions do the scoring (evaluate_network_utils.evaluate_ood_detection_method with kwargs from
ood_evaluation_kwargs.build_ood_evaluation_kwargs); this script only loops over settings and captures the
(ID, OOD) score arrays by wrapping get_AUROC_AUCPR. Each setting is wrapped in try/except so one failing method
never loses the others; a wall-clock budget (--max-minutes) stops cleanly and saves what exists.

Outputs (--out-dir): scores_<tag>.npz, meta_<tag>.json, failures_<tag>.csv
Run from the repo root:  python run_ood_eval.py --fold 0 [--out-dir out] [--max-minutes 300]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ige_lib import OOD_SETS, load_ood_membership
from ige_metrics import auroc


def default_grid():
    """(method, {flag: value}) in PRIORITY order: what matters most runs first, so a wall-clock cut
    only loses the tail. Sweep values follow PROGRESS.md (#3.3); replace via --grid-json once the
    supplementary's exact values are extracted."""
    g = [('MCP', {}),
         ('mahalanobis', {'--mahalanobis_module': 'all'}),            # every layer -> BP3
         ('KNN', {'--mahalanobis_module': 'all', '--n_neighbours': 20}),
         ('FeatureNorm', {}),                                          # every layer
         ('ODIN', {'--temperature': 1, '--noiseMagnitude': 0})]
    g += [('ODIN', {'--temperature': t, '--noiseMagnitude': e})
          for t, e in itertools.product([1, 10, 100], [1, 0.1, 0.01, 0.001, 0.0001])
          if not (t == 1 and e == 0)]
    g += [('ReAct', {'--ReAct_percentile': p}) for p in [0.6, 0.7, 0.8, 0.9]]
    g += [('ViM', {'--ViM_alpha': a, '--Feature_based_Dim': d})
          for a, d in itertools.product([0.25, 0.5, 0.75], [2, 5, 10, 20])]
    g += [('KNN', {'--mahalanobis_module': 'all', '--n_neighbours': k}) for k in [1, 5]]
    g += [('SHE', {}), ('GRAM', {}), ('gradnorm', {'--gradnorm_summation_method': 'l1'})]
    return g


def cfg_tag(extra: dict) -> str:
    return ' '.join(f'{k.lstrip("-")}={v}' for k, v in extra.items()) or 'default'


def restore_model(models_dir: Path, seed: int) -> None:
    ck = Path('outputs/saved_models/ISIC') / f'ResNet18_ISIC-{seed}.pth'
    if not ck.is_file():
        src = models_dir / ck.name
        if not src.is_file():
            raise SystemExit(f'no checkpoint for seed {seed} in outputs/ or {models_dir}')
        ck.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, ck)
    reg = Path('outputs/saved_models/model_list.csv')
    df = pd.read_csv(reg, quotechar='"') if reg.is_file() else None
    if df is None or seed not in set(df['Seed']):
        row = pd.read_csv(models_dir / f'model_row_{seed}.csv', quotechar='"')
        pd.concat([df, row], ignore_index=True).to_csv(reg, index=False, quoting=1)


def predict(net, loader, use_cuda):
    import torch
    probs, targets = [], []
    net.eval()
    with torch.no_grad():
        for x, t in loader:
            out = net(x.cuda() if use_cuda else x)
            probs.append(torch.softmax(out, 1).float().cpu().numpy())
            targets.extend(int(v) for v in t)
    return np.concatenate(probs), np.asarray(targets)


def id_task_metrics(prob, target, mal_idx):
    pred = prob.argmax(1)
    acc = float((pred == target).mean())
    classes = sorted(set(target.tolist()))
    bal = float(np.mean([(pred[target == c] == c).mean() for c in classes]))
    is_mal = target == mal_idx
    return {'accuracy': acc, 'balanced_accuracy': bal,
            'auc_malignant': auroc(prob[is_mal, mal_idx], prob[~is_mal, mal_idx]),
            'always_benign_baseline': float((~is_mal).mean()), 'n': int(len(target))}


def git_head() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return ''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--seed', type=int, default=None, help='default 100 + fold')
    ap.add_argument('--epochs', type=int, default=None, help='recorded in meta only')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--models-dir', default=None, help='restore checkpoint + registry row from here')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cuda-device', default='all')
    ap.add_argument('--max-minutes', type=float, default=300)
    ap.add_argument('--methods', nargs='*', default=None, help='only these methods')
    ap.add_argument('--grid-json', default=None, help='JSON list of [method, {flag: value}]')
    ap.add_argument('--isic-root', default='data/ISIC')
    args = ap.parse_args()
    seed = 100 + args.fold if args.seed is None else args.seed
    tag = args.tag or f'fold{args.fold}'
    os.environ.setdefault('IGE_NUM_WORKERS', str(args.workers))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    import torch
    from source.util.general_utils import select_cuda_device
    from source.util.processing_data_utils import get_dataloader
    from source.util.training_utils import get_class_weights
    from source.util.evaluate_network_utils import load_net
    import source.util.evaluate_network_utils as enu
    from source.util.ood_evaluation_kwargs import build_ood_evaluation_kwargs
    from source.util.Select_dataset import Dataset_selection_methods
    from source.util.common_args import create_parser
    from types import SimpleNamespace

    if args.models_dir:
        restore_model(Path(args.models_dir), seed)

    use_cuda = select_cuda_device(args.cuda_device)
    device_count = torch.cuda.device_count()
    parser = create_parser()
    net, net_dict, cf = load_net(str(seed), use_cuda=use_cuda)
    setting = net_dict['setting']
    num_classes = net_dict['num_classes']
    assert net_dict['Requires split'], 'ISIC models are registered with requires_split=1'

    root = Path(cf.root)
    frames = [pd.read_csv(root / n) for n in ('train.csv', 'valid.csv', 'test.csv')
              if (root / n).is_file()]
    data = pd.concat(frames)

    sel = Dataset_selection_methods(data, cf, mode='test')
    ID_dataset = sel.apply_selections(class_selections=net_dict['class_selections'],
                                      demographic_selections=net_dict['demographic_selections'],
                                      dataset_selections=net_dict['dataset_selections'],
                                      train_val_test_split_criteria=net_dict['train_val_test_split_criteria'])
    class_names = list(ID_dataset['classes_ID'])
    mal_idx, ben_idx = class_names.index('malignant'), class_names.index('benign')
    df_ID_test = cf.Database_class(cf.loader_root, ID_dataset['test_df'], cf.transform_test[setting])
    df_ID_train = cf.Database_class(cf.loader_root, ID_dataset['train_df'], cf.transform_test[setting])

    members = load_ood_membership(args.isic_root)
    ood = data.drop_duplicates('Path')
    ood = ood[ood['Path'].isin(members) & ood['Path'].map(lambda p: (root / p).is_file())]
    ood = ood.sort_values('Path').copy()
    ood['class'] = np.where(ood['malignant'] == 1, mal_idx, ben_idx)
    id_paths = set(df_ID_test.patient_ids) | set(df_ID_train.patient_ids)
    clash = set(ood['Path']) & id_paths
    if clash:
        raise SystemExit(f'{len(clash)} OOD images are also in the ID pool, e.g. {sorted(clash)[:3]}')
    df_OOD = cf.Database_class(cf.loader_root, ood, cf.transform_test[setting])
    ood_paths = np.asarray(df_OOD.patient_ids)
    ood_sets = np.asarray([';'.join(members[p]) for p in ood_paths])
    counts = {n: int(sum(n in s.split(';') for s in ood_sets)) for n in OOD_SETS}
    print(f'ID test: {len(df_ID_test)} | ID train (statistics): {len(df_ID_train)} | OOD images: '
          f'{len(df_OOD)} {counts}', flush=True)
    if counts.get('ink_red', 0) == 0 or counts.get('ink_black', 0) == 0:
        raise SystemExit('red/black ink images missing from the store -- check the data build')

    dl = {'resize': cf.image_size, 'batch_size': args.batch_size, 'shuffle': False,
          'pin_memory': use_cuda, 'device_count': device_count}
    ID_loader = get_dataloader(args=SimpleNamespace(**dl), dataset=df_ID_test)
    OOD_loader = get_dataloader(args=SimpleNamespace(**dl), dataset=df_OOD)
    trainloader = get_dataloader(args=SimpleNamespace(**dl, root=cf.loader_root), dataset=df_ID_train)

    id_prob, id_target = predict(net, ID_loader, use_cuda)
    ood_prob, ood_target = predict(net, OOD_loader, use_cuda)
    id_metrics = id_task_metrics(id_prob, id_target, mal_idx)
    print('ID task metrics:', json.dumps(id_metrics), flush=True)
    if id_metrics['balanced_accuracy'] < 0.6:
        print('WARNING: balanced accuracy < 0.60 -- the classifier barely learned; OOD results '
              'below are a smoke test, not a reproduction. Check training before spending more quota.',
              flush=True)

    from source.util.model_methods_util import add_methods_to_model
    add_methods_to_model(net)

    captured = []
    original = enu.get_AUROC_AUCPR

    def capturing(id_, ood_, *a, **k):
        captured.append((np.asarray(id_, dtype=np.float32), np.asarray(ood_, dtype=np.float32)))
        return original(id_, ood_, *a, **k)
    enu.get_AUROC_AUCPR = capturing

    grid = default_grid()
    if args.grid_json:
        grid = [(m, e) for m, e in json.loads(Path(args.grid_json).read_text())]
    if args.methods:
        grid = [(m, e) for m, e in grid if m in args.methods]

    meta_rows, id_rows, ood_rows, failures = [], [], [], []
    base = ['--seed', str(seed), '--ood_type', 'different_class', '--setting', setting,
            '--batch_size', str(args.batch_size), '--return_metrics', 'True']

    def save():
        if not id_rows:
            return
        np.savez_compressed(
            out / f'scores_{tag}.npz',
            series_id=np.arange(len(meta_rows)),
            series_method=np.asarray([r['method'] for r in meta_rows]),
            series_config=np.asarray([r['config'] for r in meta_rows]),
            series_name=np.asarray([r['name'] for r in meta_rows]),
            id_scores=np.stack(id_rows).astype(np.float32),
            ood_scores=np.stack(ood_rows).astype(np.float32),
            id_paths=np.asarray(df_ID_test.patient_ids), ood_paths=ood_paths, ood_sets=ood_sets,
            id_target=id_target, id_pred=id_prob.argmax(1), id_correct=(id_prob.argmax(1) == id_target),
            id_prob_malignant=id_prob[:, mal_idx].astype(np.float32),
            ood_target=ood_target, ood_pred=ood_prob.argmax(1),
            ood_correct=(ood_prob.argmax(1) == ood_target),
            ood_prob_malignant=ood_prob[:, mal_idx].astype(np.float32))
        pd.DataFrame(failures, columns=['method', 'config', 'error', 'seconds']).to_csv(
            out / f'failures_{tag}.csv', index=False)
        meta = {'tag': tag, 'fold': args.fold, 'seed': seed, 'epochs': args.epochs,
                'n_id': len(id_target), 'n_ood': len(ood_target), 'ood_counts': counts,
                'id_metrics': id_metrics, 'n_series': len(meta_rows), 'n_failed_configs': len(failures),
                'minutes': round((time.time() - t_start) / 60, 1), 'git': git_head(),
                'cuda': bool(use_cuda), 'gpus': device_count, 'grid_size': len(grid),
                'mal_idx': mal_idx, 'class_names': class_names,
                'fpr_convention': 'FPR at the threshold where 80% of OOD images are flagged (score <= t)'}
        (out / f'meta_{tag}.json').write_text(json.dumps(meta, indent=2))

    for i, (method, extra) in enumerate(grid, 1):
        if (time.time() - t_start) / 60 > args.max_minutes:
            print(f'TIME BUDGET ({args.max_minutes} min) reached after {i - 1}/{len(grid)} settings; '
                  f'saving what exists', flush=True)
            break
        argv = base + ['--method', method] + [str(x) for kv in extra.items() for x in kv]
        t0 = time.time()
        try:
            cargs = parser.parse_args(argv)
            cargs.verbose = False
            kw = build_ood_evaluation_kwargs(cargs, use_cuda, net_dict, num_classes, trainloader=trainloader)
            captured.clear()
            np.random.seed(seed)
            torch.manual_seed(seed)
            res = enu.evaluate_ood_detection_method(method, net, ID_loader, OOD_loader,
                                                    return_metrics=True, **kw)
            assert len(res) == len(captured), f'{len(res)} named series but {len(captured)} score pairs'
            kept = 0
            for (name, _, _), (s_id, s_ood) in zip(res, captured):
                if len(s_id) != len(id_target) or len(s_ood) != len(ood_target):
                    raise ValueError(f'score length mismatch for {name}: {len(s_id)}/{len(s_ood)}')
                meta_rows.append({'method': method, 'config': cfg_tag(extra), 'name': str(name)})
                id_rows.append(s_id)
                ood_rows.append(s_ood)
                kept += 1
            print(f'[{i}/{len(grid)}] {method} {cfg_tag(extra)}: {kept} series in {time.time() - t0:.0f}s '
                  f'(elapsed {(time.time() - t_start) / 60:.1f} min)', flush=True)
        except Exception as exc:
            failures.append([method, cfg_tag(extra), f'{type(exc).__name__}: {exc}'[:300],
                             round(time.time() - t0, 1)])
            print(f'[{i}/{len(grid)}] {method} {cfg_tag(extra)}: FAILED {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc(limit=3)
            if use_cuda:
                torch.cuda.empty_cache()
        save()

    save()
    print(f'done: {len(meta_rows)} series, {len(failures)} failed settings -> {out}', flush=True)
    return 0 if meta_rows else 1


if __name__ == '__main__':
    sys.exit(main())
