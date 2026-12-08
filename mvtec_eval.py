#!/usr/bin/env python
"""mvtec_eval.py -- evaluate one trained MVTec model on the hand-annotated ink images, all sweep settings.

Same idea as run_ood_eval.py (ISIC): loaders and the model are built once, every setting of the sweep grid is
scored by the repo's own functions, the raw per-image (ID, OOD) scores are saved, and AUROC / gap / best-setting
protocols are computed offline by aggregate_mvtec.py.

  * ID test images  = the held-out k-fold part of the object's defect-type task (class_selections of the model).
  * OOD images      = the annotated ink images of that object (data/MVTec/ink_annotations.csv: Pill red/yellow,
                      Metal nut black/blue). They all sit in test/color, which the ID task excludes, so they are
                      never in the ID pool (asserted). The colour of every OOD image is stored (`ood_sets`), so
                      which colour counts as "similar" is decided offline, not here.
  * ID statistics (Mahalanobis / KNN / ...) use the ID training split of the same fold, as in run_ood_eval.py.

Outputs (--out-dir): scores_<tag>.npz, meta_<tag>.json, failures_<tag>.csv   (tag e.g. mvtec_pill_r0_f0)
Run from the repo root:  python mvtec_eval.py --object pill --fold 0 [--repeat 0] [--models-dir out/models]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from run_mvtec_training import SETTING, ckpt_path, seed_for, tag_for
from run_ood_eval import cfg_tag, default_grid, git_head, predict


def restore_model(models_dir: Path, seed: int) -> None:
    ck = ckpt_path(seed)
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


def id_metrics_multiclass(prob, target):
    pred = prob.argmax(1)
    classes = sorted(set(target.tolist()))
    return {'accuracy': float((pred == target).mean()),
            'balanced_accuracy': float(np.mean([(pred[target == c] == c).mean() for c in classes])),
            'majority_class_baseline': float(np.bincount(target).max() / len(target)),
            'n': int(len(target))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--object', choices=sorted(SETTING), required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--repeat', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=None, help='recorded in meta only')
    ap.add_argument('--out-dir', default='out')
    ap.add_argument('--models-dir', default=None, help='restore checkpoint + registry row from here')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cuda-device', default='all')
    ap.add_argument('--max-minutes', type=float, default=60)
    ap.add_argument('--methods', nargs='*', default=None, help='only these methods')
    ap.add_argument('--grid-json', default=None, help='JSON list of [method, {flag: value}]')
    ap.add_argument('--root', default='data/MVTec')
    args = ap.parse_args()
    seed, tag = seed_for(args.object, args.repeat, args.fold), tag_for(args.object, args.repeat, args.fold)
    os.environ.setdefault('IGE_NUM_WORKERS', str(args.workers))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    import torch
    from source.util.general_utils import select_cuda_device
    from source.util.processing_data_utils import get_dataloader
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
    setting, num_classes = net_dict['setting'], net_dict['num_classes']
    assert net_dict['Requires split'], 'MVTec models are registered with requires_split=1'
    assert setting == SETTING[args.object], f'model seed {seed} has setting {setting}, expected {SETTING[args.object]}'

    root = Path(cf.root)
    data = pd.concat([pd.read_csv(root / n) for n in ('train.csv', 'valid.csv') if (root / n).is_file()])

    sel = Dataset_selection_methods(data, cf, mode='test')
    ID_dataset = sel.apply_selections(class_selections=net_dict['class_selections'],
                                      demographic_selections=net_dict['demographic_selections'],
                                      dataset_selections=net_dict['dataset_selections'],
                                      train_val_test_split_criteria=net_dict['train_val_test_split_criteria'])
    class_names = list(ID_dataset['classes_ID'])
    df_ID_test = cf.Database_class(cf.loader_root, ID_dataset['test_df'], cf.transform_test[setting])
    df_ID_train = cf.Database_class(cf.loader_root, ID_dataset['train_df'], cf.transform_test[setting])

    ann = pd.read_csv(Path(args.root) / 'ink_annotations.csv')
    obj_name = data[data['Path'].str.startswith(args.object + '/')]['Object'].iloc[0]
    ann = ann[ann['Object'] == obj_name].sort_values('Path')
    ood = data.drop_duplicates('Path').merge(ann[['Path', 'colour']], on='Path', how='inner').sort_values('Path').copy()
    ood['class'] = 0                                    # placeholder label (never used for OOD scoring)
    clash = set(ood['Path']) & (set(df_ID_test.patient_ids) | set(df_ID_train.patient_ids))
    if clash:
        raise SystemExit(f'{len(clash)} OOD images are also in the ID pool, e.g. {sorted(clash)[:3]}')
    df_OOD = cf.Database_class(cf.loader_root, ood, cf.transform_test[setting])
    ood_paths = np.asarray(df_OOD.patient_ids)
    colour_of = dict(zip(ann['Path'], ann['colour']))
    ood_sets = np.asarray([colour_of[p] for p in ood_paths])
    counts = {c: int((ood_sets == c).sum()) for c in sorted(set(ood_sets))}
    print(f'{tag}: ID test {len(df_ID_test)} | ID train (statistics) {len(df_ID_train)} | OOD {len(df_OOD)} {counts} '
          f'| classes {class_names}', flush=True)
    if len(counts) < 2:
        raise SystemExit('need both ink colours of this object among the OOD images')

    dl = {'resize': cf.image_size, 'batch_size': args.batch_size, 'shuffle': False,
          'pin_memory': use_cuda, 'device_count': device_count}
    ID_loader = get_dataloader(args=SimpleNamespace(**dl), dataset=df_ID_test)
    OOD_loader = get_dataloader(args=SimpleNamespace(**dl), dataset=df_OOD)
    trainloader = get_dataloader(args=SimpleNamespace(**dl, root=cf.loader_root), dataset=df_ID_train)

    id_prob, id_target = predict(net, ID_loader, use_cuda)
    ood_prob, _ = predict(net, OOD_loader, use_cuda)
    id_metrics = id_metrics_multiclass(id_prob, id_target)
    print('ID task metrics:', json.dumps(id_metrics), flush=True)
    if id_metrics['balanced_accuracy'] < 0.5:
        print('WARNING: balanced accuracy < 0.50 -- the defect classifier barely learned; check training.', flush=True)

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
            ood_pred=ood_prob.argmax(1))
        pd.DataFrame(failures, columns=['method', 'config', 'error', 'seconds']).to_csv(
            out / f'failures_{tag}.csv', index=False)
        meta = {'tag': tag, 'dataset': 'MVTec', 'object': args.object, 'fold': args.fold, 'repeat': args.repeat,
                'seed': seed, 'epochs': args.epochs, 'n_id': len(id_target), 'n_ood': len(ood_paths),
                'ood_counts': counts, 'id_metrics': id_metrics, 'n_series': len(meta_rows),
                'n_failed_configs': len(failures), 'minutes': round((time.time() - t_start) / 60, 1),
                'git': git_head(), 'cuda': bool(use_cuda), 'gpus': device_count, 'grid_size': len(grid),
                'class_names': class_names}
        (out / f'meta_{tag}.json').write_text(json.dumps(meta, indent=2))

    for i, (method, extra) in enumerate(grid, 1):
        if (time.time() - t_start) / 60 > args.max_minutes:
            print(f'TIME BUDGET ({args.max_minutes} min) reached after {i - 1}/{len(grid)} settings', flush=True)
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
            res = enu.evaluate_ood_detection_method(method, net, ID_loader, OOD_loader, return_metrics=True, **kw)
            assert len(res) == len(captured), f'{len(res)} named series but {len(captured)} score pairs'
            for (name, _, _), (s_id, s_ood) in zip(res, captured):
                if len(s_id) != len(id_target) or len(s_ood) != len(ood_paths):
                    raise ValueError(f'score length mismatch for {name}: {len(s_id)}/{len(s_ood)}')
                meta_rows.append({'method': method, 'config': cfg_tag(extra), 'name': str(name)})
                id_rows.append(s_id)
                ood_rows.append(s_ood)
            print(f'[{i}/{len(grid)}] {method} {cfg_tag(extra)}: {len(res)} series in {time.time() - t0:.0f}s',
                  flush=True)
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
