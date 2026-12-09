#!/usr/bin/env python
"""aggregate_mvtec.py -- MVTec (pill, metal nut) results: AUROC similar vs dissimilar ink, gap, H3, paper Table 3.

Input : outputs/mvtec_runs/{scores,meta}_mvtec_<object>_r<repeat>_f<fold>.{npz,json}  (from mvtec_eval.py)
Output: outputs/mvtec/*.csv + mvtec_summary.md (+ a figure when matplotlib is installed). numpy / pandas only.

Conventions (same as the ISIC part): a higher score means more in-distribution, ID is the positive class of
AUROC; gap = AUROC(similar) - AUROC(dissimilar) in percentage points; the paper's Delta(S-D) in Table 3 is
the mean of the pill gap and the metal-nut gap (checked on the printed rows).

"Paper-style" setting choice (as in the paper's captions): for every method, object and OOD group the sweep
setting with the highest mean AUROC over our models is reported -- chosen on the very images it is evaluated on,
so it is optimistic, exactly like the paper's; ink sets here have only 6-12 images.

Which ink colour is "similar" is not fully pinned down by the paper text we could read: the Table 22 caption
(as extracted) says pill: red similar / yellow dissimilar and metal nut: black similar / blue dissimilar, while
the colour-distance Table 17 points the other way for the nut. Main analysis: pill red, nut black (--nut-similar);
the alternative (nut: blue similar) is reported as a sensitivity block.

Run:  python aggregate_mvtec.py [--inputs outputs/mvtec_runs] [--out-dir outputs/mvtec] [--bootstrap 1000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ige_lib
from ige_lib import FAMILY, orient_scores
from ige_metrics import auroc, percentile_ci, wilcoxon_signed_rank_exact

DISPLAY = {'MCP': 'MCP', 'ODIN': 'ODIN', 'ReAct': 'ReAct', 'ViM': 'ViM', 'SHE': 'SHE', 'gradnorm': 'GradNorm',
           'mahalanobis': 'Mahalanobis', 'KNN': 'KNN', 'FeatureNorm': 'FeatureNorm', 'GRAM': 'GRAM'}
COLOURS = {'pill': ('red', 'yellow'), 'metal_nut': ('black', 'blue')}   # (default similar, default dissimilar)
# Paper Table 3 (ResNet18, AUROC %, mean over 25 seeds): pill sim, pill dis, metal-nut sim, metal-nut dis; Delta
PAPER = {'MCP': (78.46, 78.33, 58.75, 45.34, 6.77), 'ReAct': (83.72, 80.00, 59.43, 45.91, 8.62),
         'gradnorm': (80.13, 79.07, 60.34, 59.83, 0.79), 'mahalanobis': (71.86, 68.72, 69.77, 58.30, 7.31),
         'KNN': (93.33, 86.15, 71.02, 36.93, 20.64)}


def load_runs(inputs: Path):
    runs = []
    for mp in sorted(inputs.glob('meta_mvtec_*.json')):
        sp = inputs / mp.name.replace('meta_', 'scores_').replace('.json', '.npz')
        if not sp.is_file():
            continue
        meta, z = json.loads(mp.read_text()), np.load(sp, allow_pickle=False)
        keys = [f'{m}|{c}|{n}' for m, c, n in zip(z['series_method'], z['series_config'], z['series_name'])]
        oid, ood = orient_scores(z['id_scores'], z['ood_scores'], z['series_method'])
        runs.append({'meta': meta, 'obj': meta['object'], 'idx': {k: i for i, k in enumerate(keys)},
                     'method': dict(zip(keys, map(str, z['series_method']))),
                     'id': oid, 'ood': ood, 'sets': z['ood_sets'].astype(str)})
    return runs


def group_masks(run, sim_col, dis_col):
    s = run['sets']
    return {'similar': s == sim_col, 'dissimilar': s == dis_col, sim_col: s == sim_col, dis_col: s == dis_col}


def analyse(runs, mapping, boot, rng):
    """mapping: {object: (similar colour, dissimilar colour)}. Returns dict of DataFrames."""
    long_rows, best_rows, res_rows = [], [], []
    boot_gap = {}                                    # (object, method) -> array(B)
    for obj, (sc, dc) in mapping.items():
        rs = [r for r in runs if r['obj'] == obj]
        if not rs:
            continue
        common = set(rs[0]['idx'])
        for r in rs[1:]:
            common &= set(r['idx'])
        keys = sorted(common)
        auc = {}                                     # (skey, group) -> array(M)
        for k in keys:
            for g in ('similar', 'dissimilar', sc, dc):
                vals = []
                for r in rs:
                    m = group_masks(r, sc, dc)[g]
                    vals.append(auroc(r['id'][r['idx'][k]], r['ood'][r['idx'][k]][m]))
                auc[(k, g)] = np.asarray(vals)
                for r, v in zip(rs, vals):
                    long_rows.append({'object': obj, 'tag': r['meta']['tag'], 'skey': k, 'group': g, 'auroc': v})
        methods = sorted({rs[0]['method'][k] for k in keys})
        for method in methods:
            mk = [k for k in keys if rs[0]['method'][k] == method]
            best = {}
            for g in ('similar', 'dissimilar', sc, dc):
                means = {k: np.nanmean(auc[(k, g)]) for k in mk}
                kb = max(means, key=lambda k_: -np.inf if np.isnan(means[k_]) else means[k_])
                best[g] = kb
                best_rows.append({'object': obj, 'method': DISPLAY.get(method, method), 'group': g,
                                  'setting': kb, 'auroc_mean': means[kb], 'n_models': len(rs)})
            a_s, a_d = np.nanmean(auc[(best['similar'], 'similar')]), np.nanmean(auc[(best['dissimilar'], 'dissimilar')])
            per_model = auc[(best['similar'], 'similar')] - auc[(best['dissimilar'], 'dissimilar')]
            wil = wilcoxon_signed_rank_exact(per_model)
            row = {'object': obj, 'method': DISPLAY.get(method, method), 'family': FAMILY[method],
                   'similar_colour': sc, 'dissimilar_colour': dc, 'n_models': len(rs),
                   'auroc_similar': a_s, 'auroc_dissimilar': a_d, 'gap_pp': 100 * (a_s - a_d),
                   'gap_positive_models': int((per_model > 0).sum()),
                   'wilcoxon_p_one_sided_exact': wil['p_greater']}
            if boot:
                ids = [r['id'][r['idx'][best['similar']]] for r in rs]
                idd = [r['id'][r['idx'][best['dissimilar']]] for r in rs]
                os_ = [r['ood'][r['idx'][best['similar']]][r['sets'] == sc] for r in rs]
                od_ = [r['ood'][r['idx'][best['dissimilar']]][r['sets'] == dc] for r in rs]
                ns, nd = len(os_[0]), len(od_[0])
                gb = np.empty(boot)
                for b in range(boot):
                    i_s, i_d = rng.integers(0, ns, ns), rng.integers(0, nd, nd)
                    gb[b] = 100 * (np.nanmean([auroc(ids[m], os_[m][i_s]) for m in range(len(rs))]) -
                                   np.nanmean([auroc(idd[m], od_[m][i_d]) for m in range(len(rs))]))
                boot_gap[(obj, method)] = gb
                row['boot_gap_ci_low_pp'], row['boot_gap_ci_high_pp'] = percentile_ci(gb)
            res_rows.append(row)
    res = pd.DataFrame(res_rows)

    # Delta(S-D) = mean of the object gaps, as in the paper's Table 3
    delta_rows = []
    if len(res):
        for method, g in res.groupby('method'):
            raw = [k for k in DISPLAY if DISPLAY[k] == method][0]
            d = {'method': method, 'family': FAMILY[raw], 'n_objects': len(g), 'delta_pp': g['gap_pp'].mean()}
            for o in g['object']:
                d[f'gap_{o}_pp'] = float(g[g['object'] == o]['gap_pp'].iloc[0])
            objs = list(g['object'])
            if boot and all((o, raw) in boot_gap for o in objs):
                db = np.mean([boot_gap[(o, raw)] for o in objs], axis=0)
                d['delta_ci_low_pp'], d['delta_ci_high_pp'] = percentile_ci(db)
            delta_rows.append(d)
    delta = pd.DataFrame(delta_rows)

    fam = pd.DataFrame()
    if len(delta):
        rows = []
        for f, g in delta.groupby('family'):
            rows.append({'family': f, 'n_methods': len(g), 'mean_delta_pp': g['delta_pp'].mean(),
                         'methods': ', '.join(g['method'])})
        fam = pd.DataFrame(rows)
        if boot and {'feature', 'confidence'} <= set(delta['family']):
            def fam_mean(f):
                ms = [m for m in delta[delta['family'] == f]['method']]
                raws = [[k for k in DISPLAY if DISPLAY[k] == m][0] for m in ms]
                return np.mean([np.mean([boot_gap[(o, r)] for o in mapping if (o, r) in boot_gap], axis=0)
                                for r in raws], axis=0)
            diff = fam_mean('feature') - fam_mean('confidence')
            lo, hi = percentile_ci(diff)
            fam['feature_minus_confidence_pp'] = float(
                fam[fam.family == 'feature'].mean_delta_pp.iloc[0] - fam[fam.family == 'confidence'].mean_delta_pp.iloc[0])
            fam['boot_ci_low_pp'], fam['boot_ci_high_pp'] = lo, hi
    return {'long': pd.DataFrame(long_rows), 'best': pd.DataFrame(best_rows), 'results': res,
            'delta': delta, 'family': fam}


def paper_comparison(res):
    rows = []
    for _, r in res.iterrows():
        raw = [k for k in DISPLAY if DISPLAY[k] == r['method']][0]
        if raw not in PAPER:
            continue
        ps, pd_, ns, nd, _ = PAPER[raw]
        p_sim, p_dis = (ps, pd_) if r['object'] == 'pill' else (ns, nd)
        for grp, ours, paper in (('similar', r['auroc_similar'], p_sim), ('dissimilar', r['auroc_dissimilar'], p_dis)):
            rows.append({'object': r['object'], 'method': r['method'], 'group': grp, 'ours': ours, 'paper': paper / 100,
                         'diff_pp': 100 * ours - paper, 'within_3pp': abs(100 * ours - paper) <= 3.0})
        rows.append({'object': r['object'], 'method': r['method'], 'group': 'gap_pp', 'ours': r['gap_pp'],
                     'paper': p_sim - p_dis, 'diff_pp': r['gap_pp'] - (p_sim - p_dis),
                     'within_3pp': abs(r['gap_pp'] - (p_sim - p_dis)) <= 3.0,
                     'gap_sign_matches': bool(np.sign(r['gap_pp']) == np.sign(p_sim - p_dis))})
    return pd.DataFrame(rows)


def block(title, df, cols=None):
    if df is None or df.empty:
        return f'\n### {title}\n(none)\n'
    return f'\n### {title}\n```\n{df.to_string(index=False, float_format=lambda x: f"{x:.3f}")}\n```\n'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--inputs', default='outputs/mvtec_runs')
    ap.add_argument('--out-dir', default='outputs/mvtec')
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--nut-similar', choices=['black', 'blue'], default='black')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--keep-raw-sign', action='store_true', help='do NOT negate the ViM scores (see ige_lib.FLIP_SCORE_METHODS)')
    args = ap.parse_args()
    if args.keep_raw_sign:
        ige_lib.FLIP_SCORE_METHODS.clear()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(Path(args.inputs))
    if not runs:
        raise SystemExit(f'no meta_mvtec_*.json + scores_mvtec_*.npz in {args.inputs}')
    rng = np.random.default_rng(args.seed)

    nut_dis = 'blue' if args.nut_similar == 'black' else 'black'
    main_map = {'pill': ('red', 'yellow'), 'metal_nut': (args.nut_similar, nut_dis)}
    alt_map = {'pill': ('red', 'yellow'), 'metal_nut': (nut_dis, args.nut_similar)}
    A = analyse(runs, main_map, args.bootstrap, rng)
    B = analyse(runs, alt_map, 0, rng)

    A['long'].to_csv(out / 'per_series_metrics.csv', index=False)
    A['best'].to_csv(out / 'selected_settings.csv', index=False)
    A['results'].to_csv(out / 'mvtec_results.csv', index=False)
    A['delta'].to_csv(out / 'mvtec_delta.csv', index=False)
    A['family'].to_csv(out / 'h3_family_summary.csv', index=False)
    cmp_ = paper_comparison(A['results'])
    cmp_.to_csv(out / 'paper_comparison_table3.csv', index=False)
    B['delta'].to_csv(out / 'sensitivity_nut_similarity_delta.csv', index=False)

    idm = pd.DataFrame([{'tag': r['meta']['tag'], 'object': r['obj'], 'fold': r['meta']['fold'],
                         'repeat': r['meta']['repeat'], **r['meta']['id_metrics'],
                         'n_ood': r['meta']['n_ood'], 'ood_counts': json.dumps(r['meta']['ood_counts'])}
                        for r in runs])
    idm.to_csv(out / 'id_metrics.csv', index=False)

    n_models = idm.groupby('object').size().to_dict()
    md = [f'# MVTec (pill, metal nut) summary (generated by aggregate_mvtec.py)\n',
          f'Models per object: {n_models}. OOD images (ink): {runs[0]["meta"]["ood_counts"]} (first run).\n',
          f'Similar/dissimilar: pill red/yellow; metal nut {main_map["metal_nut"][0]}/{main_map["metal_nut"][1]}.\n',
          block('ID task (defect-type classification) per model', idm.drop(columns=['ood_counts'])),
          block('Gap per object and method (paper-style setting)',
                A['results'].drop(columns=['similar_colour', 'dissimilar_colour'])),
          block('Delta(S-D) = mean of the object gaps, per method', A['delta']),
          block('H3: feature-based vs confidence-based', A['family']),
          block('Paper Table 3 vs ours (5 overlapping methods)', cmp_),
          block('Sensitivity: swap similar/dissimilar for the metal nut', B['delta'])]
    (out / 'mvtec_summary.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        d = A['delta'].sort_values('delta_pp')
        fig, ax = plt.subplots(figsize=(7, 4))
        col = d['family'].map({'feature': '#1f77b4', 'confidence': '#ff7f0e'})
        ax.barh(d['method'], d['delta_pp'], color=col)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_xlabel('Delta(S-D): AUROC(similar) - AUROC(dissimilar), pp (mean of pill and metal nut)')
        ax.set_title('MVTec: gap by method (blue = feature-based, orange = confidence-based)')
        fig.tight_layout()
        fig.savefig(out / 'mvtec_delta_by_method.png', dpi=150)
    except Exception as e:
        print('figure skipped:', e)
    print('wrote results to', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
