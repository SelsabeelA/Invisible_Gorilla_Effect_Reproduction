#!/usr/bin/env python
"""aggregate_results.py -- turn the per-fold score files into every Part I / Part III table and figure.

Input : directories containing scores_<tag>.npz + meta_<tag>.json written by run_ood_eval.py
        (searched recursively). Tags starting with --bp4-prefix (default 'bp4') are the single longer
        run for BP4; every other tag is a main fold.
Output: --out-dir (default outputs/part1):
  per_series_metrics.csv   AUROC + FPR@TPR80 for every (fold, setting, OOD group)
  selected_settings.csv    the setting chosen for every method under each protocol
  results_partI.csv        plan schema (method, artefact, similar/dissimilar, fold, AUROC, AURC, FPR@TPR80)
                           for red (similar) vs black (dissimilar) ink at the paper-style setting
  gap_summary.csv          per method: AUROC red/black, gap (pp and relative %), bootstrap CI over OOD
                           images (BP2), exact Wilcoxon over folds (BP2), H1/H2 family tags
  h2_family_summary.csv    feature-based vs confidence-based mean gap
  bp1_protocols.csv        gap under: paper-style tuning on the test artefact / chart-tuned (BP1) / defaults
  bp3_layer_gaps.csv       gap for every layer (Mahalanobis, FeatureNorm) and every layer x k (KNN)
  bp4_epochs.csv           30-epoch fold vs the longer run (only if a bp4 run exists)
  id_metrics.csv           accuracy / balanced accuracy / AUC of the ID task per fold
  extra_sets.csv           AUROC for green ink and the chart groups at the paper-style setting
  paper_comparison.csv     only with --paper-csv (method, ood_set, paper_auroc, paper_ci_low, paper_ci_high)
  part1_summary.md, figures/*.png (if matplotlib is installed)

Definitions: gap = AUROC(similar) - AUROC(dissimilar) in percentage points. 'Paper-style' = the setting with
the highest mean-over-folds AUROC, chosen separately for every (method, OOD group) on the test data itself,
which is what the paper does and what BP1 questions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import ige_lib
from ige_lib import OOD_SETS, FAMILY, orient_scores
from ige_metrics import auroc, fpr_at_tpr, aurc, wilcoxon_signed_rank_exact, percentile_ci

SIM, DIS = 'ink_red', 'ink_black'
CHART_SIM, CHART_DIS = 'chart_red', 'chart_blue'
DISPLAY = {'MCP': 'MCP', 'ODIN': 'ODIN', 'ReAct': 'ReAct', 'ViM': 'ViM', 'SHE': 'SHE',
           'gradnorm': 'GradNorm', 'mahalanobis': 'Mahalanobis', 'KNN': 'KNN',
           'FeatureNorm': 'FeatureNorm', 'GRAM': 'GRAM'}
PER_LAYER_METHODS = ['mahalanobis', 'KNN', 'FeatureNorm']
DEFAULT_CONFIG = {'ODIN': 'temperature=1 noiseMagnitude=0', 'ReAct': 'ReAct_percentile=0.7',
                  'ViM': 'ViM_alpha=0.25 Feature_based_Dim=20',
                  'KNN': 'mahalanobis_module=all n_neighbours=20',
                  'mahalanobis': 'mahalanobis_module=all'}


class Run:
    def __init__(self, npz_path: Path):
        self.z = {k: v for k, v in np.load(npz_path, allow_pickle=False).items()}
        self.z['id_scores'], self.z['ood_scores'] = orient_scores(self.z['id_scores'], self.z['ood_scores'],
                                                                  self.z['series_method'])
        self.meta = json.loads(npz_path.with_name(npz_path.name.replace('scores_', 'meta_')
                                                  .replace('.npz', '.json')).read_text())
        self.tag, self.fold = self.meta['tag'], int(self.meta['fold'])
        self.masks = {n: np.array([n in s.split(';') for s in self.z['ood_sets']])
                      for n in OOD_SETS}


def load_runs(dirs):
    runs = []
    for d in dirs:
        for f in sorted(Path(d).rglob('scores_*.npz')):
            if f.with_name(f.name.replace('scores_', 'meta_').replace('.npz', '.json')).is_file():
                runs.append(Run(f))
    return runs


def series_table(run: Run) -> pd.DataFrame:
    z = run.z
    df = pd.DataFrame({'method': z['series_method'], 'config': z['series_config'],
                       'name': z['series_name']})
    df['pos'] = df.groupby(['method', 'config']).cumcount()
    df['skey'] = df['method'] + '|' + df['config'] + '|' + df['name']
    return df


def run_metrics(run: Run) -> pd.DataFrame:
    st, z, rows = series_table(run), run.z, []
    for s, srow in enumerate(st.itertuples()):
        idsc = z['id_scores'][s]
        for name, mk in run.masks.items():
            if not mk.any():
                continue
            oo = z['ood_scores'][s][mk]
            rows.append({'tag': run.tag, 'fold': run.fold, 'skey': srow.skey, 'method': srow.method,
                         'config': srow.config, 'name': srow.name, 'pos': srow.pos, 'ood_set': name,
                         'auroc': auroc(idsc, oo), 'fpr80': fpr_at_tpr(idsc, oo, 0.8),
                         'n_ood': int(mk.sum())})
    return pd.DataFrame(rows)


def mean_auroc(df: pd.DataFrame) -> pd.DataFrame:
    """mean AUROC over folds per (skey, ood_set); only settings present in every fold."""
    n_folds = df['fold'].nunique()
    g = df.dropna(subset=['auroc']).groupby(['method', 'config', 'name', 'pos', 'skey', 'ood_set'])
    m = g['auroc'].agg(['mean', 'count']).reset_index()
    return m[m['count'] == n_folds].rename(columns={'mean': 'auroc_mean'})


def best_skey(mean_df, method, ood_set):
    sub = mean_df[(mean_df['method'] == method) & (mean_df['ood_set'] == ood_set)]
    return None if sub.empty else sub.loc[sub['auroc_mean'].idxmax(), 'skey']


def default_skey(mean_df, method):
    sub = mean_df[(mean_df['method'] == method) & (mean_df['ood_set'] == SIM)]
    if method in DEFAULT_CONFIG:
        sub = sub[sub['config'] == DEFAULT_CONFIG[method]]
    if sub.empty:
        return None
    if method in PER_LAYER_METHODS:                   # repo default module -1 = the last layer
        return sub.loc[sub['pos'].idxmax(), 'skey']
    return sub.iloc[0]['skey']


def per_fold(df, skey, ood_set, col='auroc'):
    sub = df[(df['skey'] == skey) & (df['ood_set'] == ood_set)].set_index('fold')[col]
    return sub.sort_index()


def u_values(run: Run, skey_idx: int, ood_set: str):
    """per-OOD-image contribution to AUROC: P(ID score > ood score) + 0.5 P(tie)."""
    z = run.z
    idsc = np.sort(np.nan_to_num(z['id_scores'][skey_idx].astype(np.float64), nan=-1e30,
                                 posinf=1e30, neginf=-1e30))
    mk = run.masks[ood_set]
    x = np.nan_to_num(z['ood_scores'][skey_idx][mk].astype(np.float64), nan=-1e30,
                      posinf=1e30, neginf=-1e30)
    lo, hi = np.searchsorted(idsc, x, 'left'), np.searchsorted(idsc, x, 'right')
    u = ((len(idsc) - hi) + 0.5 * (hi - lo)) / len(idsc)
    return pd.Series(u, index=z['ood_paths'][mk])


def skey_index(run: Run, skey: str):
    st = series_table(run)
    hit = st.index[st['skey'] == skey]
    return int(hit[0]) if len(hit) else None


def bootstrap_gap(runs, skey_sim, skey_dis, B, rng):
    """CI of (mean-over-folds AUROC similar) - (same, dissimilar) resampling OOD images.
    The same resampled image indices are used in every fold, ID images stay fixed."""
    us, ud = [], []
    for r in runs:
        i_s, i_d = skey_index(r, skey_sim), skey_index(r, skey_dis)
        if i_s is None or i_d is None:
            continue
        us.append(u_values(r, i_s, SIM))
        ud.append(u_values(r, i_d, DIS))
    if not us:
        return None
    ubar_s = pd.concat(us, axis=1).dropna().mean(axis=1).to_numpy()
    ubar_d = pd.concat(ud, axis=1).dropna().mean(axis=1).to_numpy()
    gaps = np.empty(B)
    auc_s, auc_d = np.empty(B), np.empty(B)
    for b in range(B):
        a = ubar_s[rng.integers(0, len(ubar_s), len(ubar_s))].mean()
        c = ubar_d[rng.integers(0, len(ubar_d), len(ubar_d))].mean()
        auc_s[b], auc_d[b], gaps[b] = a, c, a - c
    return {'sim': percentile_ci(auc_s), 'dis': percentile_ci(auc_d), 'gap': percentile_ci(gaps),
            'p_gap_le_0': float(np.mean(gaps <= 0)), 'n_sim': len(ubar_s), 'n_dis': len(ubar_d)}


def pp(x):
    return 100.0 * x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--inputs', nargs='+', default=['outputs/part1_runs'])
    ap.add_argument('--out-dir', default='outputs/part1')
    ap.add_argument('--bp4-prefix', default='bp4')
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--keep-raw-sign', action='store_true', help='do NOT negate the ViM scores (see ige_lib.FLIP_SCORE_METHODS)')
    ap.add_argument('--paper-csv', default=None)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if args.keep_raw_sign:
        ige_lib.FLIP_SCORE_METHODS.clear()
    out = Path(args.out_dir)
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    runs = load_runs(args.inputs)
    main_runs = sorted([r for r in runs if not r.tag.startswith(args.bp4_prefix)], key=lambda r: r.fold)
    bp4_runs = [r for r in runs if r.tag.startswith(args.bp4_prefix)]
    if not main_runs:
        print('no main-fold score files found in', args.inputs)
        return 1
    print(f'main folds: {[r.tag for r in main_runs]}; bp4 runs: {[r.tag for r in bp4_runs]}')

    md = pd.concat([run_metrics(r) for r in main_runs], ignore_index=True)
    md.to_csv(out / 'per_series_metrics.csv', index=False)
    mean_df = mean_auroc(md)
    methods = [m for m in DISPLAY if m in set(md['method'])]

    id_rows = [{'tag': r.tag, 'fold': r.fold, 'seed': r.meta['seed'], **r.meta['id_metrics']}
               for r in main_runs + bp4_runs]
    pd.DataFrame(id_rows).to_csv(out / 'id_metrics.csv', index=False)

    sel_rows, gap_rows, res_rows, extra_rows = [], [], [], []
    for m in methods:
        k_sim, k_dis = best_skey(mean_df, m, SIM), best_skey(mean_df, m, DIS)
        if k_sim is None or k_dis is None:
            continue
        sel_rows += [{'protocol': 'paper_style', 'method': m, 'ood_set': SIM, 'skey': k_sim},
                     {'protocol': 'paper_style', 'method': m, 'ood_set': DIS, 'skey': k_dis}]
        a_s, a_d = per_fold(md, k_sim, SIM), per_fold(md, k_dis, DIS)
        f_s, f_d = per_fold(md, k_sim, SIM, 'fpr80'), per_fold(md, k_dis, DIS, 'fpr80')
        gaps = a_s - a_d
        bs = bootstrap_gap(main_runs, k_sim, k_dis, args.bootstrap, rng)
        wil = wilcoxon_signed_rank_exact(gaps.to_numpy())
        mean_s, mean_d = a_s.mean(), a_d.mean()
        gap_rows.append({
            'method': DISPLAY[m], 'family': FAMILY.get(m, ''), 'folds': len(gaps),
            'auroc_similar_mean': mean_s, 'auroc_similar_std': a_s.std(ddof=1) if len(a_s) > 1 else np.nan,
            'auroc_dissimilar_mean': mean_d, 'auroc_dissimilar_std': a_d.std(ddof=1) if len(a_d) > 1 else np.nan,
            'gap_pp': pp(mean_s - mean_d), 'gap_pp_std_over_folds': pp(gaps.std(ddof=1)) if len(gaps) > 1 else np.nan,
            'gap_relative_pct': 100.0 * (mean_s / mean_d - 1.0) if mean_d else np.nan,
            'gap_sign_positive_folds': int((gaps > 0).sum()),
            'boot_gap_ci_low_pp': pp(bs['gap'][0]) if bs else np.nan,
            'boot_gap_ci_high_pp': pp(bs['gap'][1]) if bs else np.nan,
            'boot_auroc_similar_ci': f'{bs["sim"][0]:.3f}-{bs["sim"][1]:.3f}' if bs else '',
            'boot_auroc_dissimilar_ci': f'{bs["dis"][0]:.3f}-{bs["dis"][1]:.3f}' if bs else '',
            'boot_p_gap_le_0': bs['p_gap_le_0'] if bs else np.nan,
            'n_similar_images': bs['n_sim'] if bs else np.nan, 'n_dissimilar_images': bs['n_dis'] if bs else np.nan,
            'wilcoxon_p_one_sided_exact': wil['p_greater'], 'wilcoxon_p_two_sided_exact': wil['p_two_sided'],
            'wilcoxon_min_attainable_two_sided_p': wil['p_min_two_sided'],
            'setting_similar': k_sim, 'setting_dissimilar': k_dis})
        # AURC (ID + the OOD group, ID-task correctness) at the selected settings, per fold
        for r in main_runs:
            for ood_set, key, role, auc, fpr in ((SIM, k_sim, 'similar', a_s, f_s),
                                                 (DIS, k_dis, 'dissimilar', a_d, f_d)):
                idx = skey_index(r, key)
                mk = r.masks[ood_set]
                conf = np.concatenate([r.z['id_scores'][idx], r.z['ood_scores'][idx][mk]])
                cor = np.concatenate([r.z['id_correct'], r.z['ood_correct'][mk]])
                res_rows.append({'method': DISPLAY[m], 'artefact': 'ink', 'similar/dissimilar': role,
                                 'fold': r.fold, 'AUROC': auc.get(r.fold, np.nan),
                                 'AURC': aurc(cor, conf), 'FPR@TPR80': fpr.get(r.fold, np.nan),
                                 'ood_set': ood_set, 'setting': key})
        for es in ('ink_green', CHART_SIM, CHART_DIS):
            k = best_skey(mean_df, m, es)
            if k is not None:
                v = per_fold(md, k, es)
                extra_rows.append({'method': DISPLAY[m], 'ood_set': es, 'role': OOD_SETS[es]['role'],
                                   'auroc_mean': v.mean(), 'auroc_std': v.std(ddof=1) if len(v) > 1 else np.nan,
                                   'n_images': int(md[(md['skey'] == k) & (md['ood_set'] == es)]['n_ood'].iloc[0]),
                                   'setting': k})
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(out / 'gap_summary.csv', index=False)
    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(out / 'results_partI.csv', index=False)
    pd.DataFrame(extra_rows).to_csv(out / 'extra_sets.csv', index=False)

    # ---- H2: feature-based vs confidence-based
    h2 = []
    for fam, sub in gap_df.groupby('family'):
        h2.append({'family': fam, 'n_methods': len(sub), 'mean_gap_pp': sub['gap_pp'].mean(),
                   'std_gap_pp_over_methods': sub['gap_pp'].std(ddof=1) if len(sub) > 1 else np.nan,
                   'methods': ', '.join(sub['method'])})
    h2_df = pd.DataFrame(h2)
    if set(h2_df['family']) >= {'feature', 'confidence'}:
        f = gap_df[gap_df['family'] == 'feature']['gap_pp'].to_numpy()
        c = gap_df[gap_df['family'] == 'confidence']['gap_pp'].to_numpy()
        diffs = [f[rng.integers(0, len(f), len(f))].mean() - c[rng.integers(0, len(c), len(c))].mean()
                 for _ in range(args.bootstrap)]
        lo, hi = percentile_ci(diffs)
        h2_df['feature_minus_confidence_pp'] = f.mean() - c.mean()
        h2_df['boot_ci_low_pp'], h2_df['boot_ci_high_pp'] = lo, hi
    h2_df.to_csv(out / 'h2_family_summary.csv', index=False)

    # ---- BP1: three tuning protocols
    bp1 = []
    for m in methods:
        protos = {}
        k_sim, k_dis = best_skey(mean_df, m, SIM), best_skey(mean_df, m, DIS)
        if k_sim and k_dis:
            protos['paper_style (tuned on each ink test set)'] = (k_sim, k_dis)
        c = mean_df[(mean_df['method'] == m) & (mean_df['ood_set'].isin([CHART_SIM, CHART_DIS]))]
        if set(c['ood_set']) == {CHART_SIM, CHART_DIS}:
            piv = c.pivot_table(index='skey', columns='ood_set', values='auroc_mean').dropna()
            if len(piv):
                kc = (piv[CHART_SIM] + piv[CHART_DIS]).idxmax()
                protos['BP1 chart-tuned (one setting, chosen on colour charts only)'] = (kc, kc)
                sel_rows += [{'protocol': 'bp1_chart_tuned', 'method': m, 'ood_set': 'both_ink', 'skey': kc}]
        kd = default_skey(mean_df, m)
        if kd:
            protos['defaults (no tuning)'] = (kd, kd)
        for name, (ks, kd_) in protos.items():
            a_s, a_d = per_fold(md, ks, SIM), per_fold(md, kd_, DIS)
            if len(a_s) and len(a_d):
                g = a_s - a_d
                bp1.append({'method': DISPLAY[m], 'protocol': name, 'auroc_similar': a_s.mean(),
                            'auroc_dissimilar': a_d.mean(), 'gap_pp': pp(g.mean()),
                            'gap_pp_std_over_folds': pp(g.std(ddof=1)) if len(g) > 1 else np.nan,
                            'setting_similar': ks, 'setting_dissimilar': kd_})
    pd.DataFrame(bp1).to_csv(out / 'bp1_protocols.csv', index=False)
    pd.DataFrame(sel_rows).to_csv(out / 'selected_settings.csv', index=False)

    # ---- BP3: gap at every layer / k
    bp3 = []
    for m in PER_LAYER_METHODS:
        for cfg in sorted(set(md[md['method'] == m]['config'])):
            sub = md[(md['method'] == m) & (md['config'] == cfg)]
            for (skey, pos, name), grp in sub.groupby(['skey', 'pos', 'name']):
                s_ = grp[grp['ood_set'] == SIM].set_index('fold')['auroc']
                d_ = grp[grp['ood_set'] == DIS].set_index('fold')['auroc']
                if len(s_) and len(d_):
                    bp3.append({'method': DISPLAY[m], 'config': cfg, 'layer_index': pos, 'layer': name,
                                'auroc_similar': s_.mean(), 'auroc_dissimilar': d_.mean(),
                                'gap_pp': pp((s_ - d_).mean())})
    bp3_df = pd.DataFrame(bp3)
    bp3_df.to_csv(out / 'bp3_layer_gaps.csv', index=False)

    # ---- BP4: 30 epochs vs the longer run (fold-wise comparison on the same fold)
    bp4_df = pd.DataFrame()
    if bp4_runs:
        rows = []
        for r4 in bp4_runs:
            base = [r for r in main_runs if r.fold == r4.fold]
            if not base:
                continue
            for label, rr in ((f'{base[0].meta.get("epochs") or 30} epochs (main fold {r4.fold})', base[0]),
                              (f'{r4.meta.get("epochs") or "longer"} epochs ({r4.tag})', r4)):
                d = run_metrics(rr)
                mm = mean_auroc(d)
                for m in methods:
                    ks, kd = best_skey(mm, m, SIM), best_skey(mm, m, DIS)
                    if ks and kd:
                        a_s = float(mm[(mm['skey'] == ks) & (mm['ood_set'] == SIM)]['auroc_mean'].iloc[0])
                        a_d = float(mm[(mm['skey'] == kd) & (mm['ood_set'] == DIS)]['auroc_mean'].iloc[0])
                        rows.append({'run': label, 'method': DISPLAY[m], 'auroc_similar': a_s,
                                     'auroc_dissimilar': a_d, 'gap_pp': pp(a_s - a_d),
                                     'id_balanced_accuracy': rr.meta['id_metrics']['balanced_accuracy']})
        bp4_df = pd.DataFrame(rows)
        bp4_df.to_csv(out / 'bp4_epochs.csv', index=False)

    # ---- paper comparison (optional)
    if args.paper_csv and Path(args.paper_csv).is_file():
        pc = pd.read_csv(args.paper_csv)
        for col in ('paper_auroc', 'paper_ci_low', 'paper_ci_high'):
            if pc[col].max() > 1.5:
                pc[col] = pc[col] / 100.0
        rows = []
        for r in pc.itertuples():
            ours = gap_df[gap_df['method'] == r.method]
            if ours.empty or pd.isna(r.paper_auroc):
                continue
            val = float(ours['auroc_similar_mean' if r.ood_set == SIM else 'auroc_dissimilar_mean'].iloc[0])
            within_ci = (not pd.isna(r.paper_ci_low)) and r.paper_ci_low <= val <= r.paper_ci_high
            rows.append({'method': r.method, 'ood_set': r.ood_set, 'ours': val, 'paper': r.paper_auroc,
                         'diff_pp': pp(val - r.paper_auroc), 'within_paper_ci': within_ci,
                         'within_3pp': abs(val - r.paper_auroc) <= 0.03,
                         'criterion_met': bool(within_ci or abs(val - r.paper_auroc) <= 0.03)})
        comp = pd.DataFrame(rows)
        if len(comp):
            gaps_paper = comp.pivot_table(index='method', columns='ood_set', values='paper')
            if {SIM, DIS} <= set(gaps_paper.columns):
                sign = np.sign(gaps_paper[SIM] - gaps_paper[DIS])
                ours_sign = np.sign(gap_df.set_index('method')['gap_pp'])
                comp['gap_sign_matches'] = comp['method'].map(lambda m_: bool(sign.get(m_) == ours_sign.get(m_)))
            comp.to_csv(out / 'paper_comparison.csv', index=False)
    else:
        tmpl = pd.DataFrame([{'method': DISPLAY[m], 'ood_set': s, 'paper_auroc': '', 'paper_ci_low': '',
                              'paper_ci_high': ''} for m in methods for s in (SIM, DIS)])
        tmpl.to_csv(out / 'paper_table2_template.csv', index=False)

    # ---- summary + figures
    def block(title, df):
        return f'\n### {title}\n```\n{df.to_string(index=False, float_format=lambda x: f"{x:.3f}")}\n```\n'
    summary = ['# Part I / III summary (generated by aggregate_results.py)\n',
               f'Folds: {[r.fold for r in main_runs]} | OOD images: {main_runs[0].meta["ood_counts"]}\n']
    summary.append(block('ID task per fold', pd.DataFrame(id_rows)))
    if len(gap_df):
        summary.append(block('H1 / BP2: gap = AUROC(red ink) - AUROC(black ink)',
                             gap_df[['method', 'family', 'auroc_similar_mean', 'auroc_dissimilar_mean', 'gap_pp',
                                     'gap_relative_pct', 'boot_gap_ci_low_pp', 'boot_gap_ci_high_pp',
                                     'wilcoxon_p_one_sided_exact', 'gap_sign_positive_folds']]))
    summary.append(block('H2: family means', h2_df))
    if bp1:
        summary.append(block('BP1: tuning protocols', pd.DataFrame(bp1).drop(columns=['setting_similar', 'setting_dissimilar'])))
    if len(bp4_df):
        summary.append(block('BP4: epochs', bp4_df))
    (out / 'part1_summary.md').write_text('\n'.join(summary), encoding='utf-8')
    print('\n'.join(summary))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if len(gap_df):
            fig, ax = plt.subplots(figsize=(8, 4))
            x = np.arange(len(gap_df))
            ax.bar(x - 0.2, gap_df['auroc_similar_mean'], 0.4, label='red ink (similar)', color='#c0392b')
            ax.bar(x + 0.2, gap_df['auroc_dissimilar_mean'], 0.4, label='black ink (dissimilar)', color='#34495e')
            ax.set_xticks(x)
            ax.set_xticklabels(gap_df['method'], rotation=40, ha='right')
            ax.set_ylabel('AUROC (mean over folds)')
            ax.axhline(0.5, color='grey', lw=0.8, ls=':')
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / 'figures' / 'h1_auroc_red_vs_black.png', dpi=160)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(8, 4))
            lo = gap_df['gap_pp'] - gap_df['boot_gap_ci_low_pp']
            hi = gap_df['boot_gap_ci_high_pp'] - gap_df['gap_pp']
            colours = ['#2471a3' if f == 'feature' else '#b9770e' for f in gap_df['family']]
            ax.bar(x, gap_df['gap_pp'], yerr=[lo, hi], color=colours, capsize=3)
            ax.axhline(0, color='black', lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(gap_df['method'], rotation=40, ha='right')
            ax.set_ylabel('gap = AUROC(red) - AUROC(black)  [pp]')
            ax.set_title('blue = feature-based, orange = confidence-based; bars = 95% bootstrap CI')
            fig.tight_layout()
            fig.savefig(out / 'figures' / 'h2_gap_by_method.png', dpi=160)
            plt.close(fig)
        if len(bp3_df):
            fig, ax = plt.subplots(figsize=(8, 4))
            for (m, cfg), grp in bp3_df.groupby(['method', 'config']):
                ax.plot(grp['layer_index'], grp['gap_pp'], label=f'{m} {cfg.replace("mahalanobis_module=all", "").strip()}', lw=1)
            ax.axhline(0, color='black', lw=0.8)
            ax.set_xlabel('layer index (network order)')
            ax.set_ylabel('gap [pp]')
            ax.legend(fontsize=6)
            fig.tight_layout()
            fig.savefig(out / 'figures' / 'bp3_gap_by_layer.png', dpi=160)
            plt.close(fig)
    except ImportError:
        print('matplotlib not installed -> figures skipped (tables are complete)')
    print(f'\nwrote results to {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
