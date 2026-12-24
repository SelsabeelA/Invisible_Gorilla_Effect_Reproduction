#!/usr/bin/env python
"""make_deck.py -- build the Group 30 presentation (docs/Group30_InvisibleGorilla.pptx) from the result CSVs.

Every number on the slides is read from outputs/part1, outputs/mvtec and paper_table2.csv, so re-running after a
new aggregation refreshes the deck. Parts that belong to Harshit (Part II) and Parnian (Part IV), and the group
slides (related work, broader impact), are yellow dashed placeholder boxes marked "TO FILL".

    pip install python-pptx matplotlib pandas
    python docs/make_deck.py            # writes docs/Group30_InvisibleGorilla.pptx and docs/figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / 'docs' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
P1, MV = ROOT / 'outputs' / 'part1', ROOT / 'outputs' / 'mvtec'
REPO_URL = 'https://github.com/SelsabeelA/Invisible_Gorilla_Effect_Reproduction'

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'      # reference palette slots 1-3
INK, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
KTH = RGBColor(0x19, 0x54, 0xA6)
FAMILY_COL = {'feature': BLUE, 'confidence': ORANGE}
ORDER = ['Mahalanobis', 'KNN', 'GRAM', 'FeatureNorm', 'MCP', 'ODIN', 'ReAct', 'ViM', 'SHE', 'GradNorm']

plt.rcParams.update({'font.family': ['Calibri', 'DejaVu Sans'], 'font.size': 12, 'axes.edgecolor': '#999999',
                     'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 100})

# ------------------------------------------------------------------ data
gap = pd.read_csv(P1 / 'gap_summary.csv').set_index('method').loc[ORDER]
fam = pd.read_csv(P1 / 'h2_family_summary.csv').set_index('family')
idm = pd.read_csv(P1 / 'id_metrics.csv')
bp1 = pd.read_csv(P1 / 'bp1_protocols.csv')
bp3 = pd.read_csv(P1 / 'bp3_layer_gaps.csv')
bp4 = pd.read_csv(P1 / 'bp4_epochs.csv')
cmp1 = pd.read_csv(P1 / 'paper_comparison.csv')
mv = pd.read_csv(MV / 'mvtec_results.csv')
mvd = pd.read_csv(MV / 'mvtec_delta.csv')
mvf = pd.read_csv(MV / 'h3_family_summary.csv')
mvid = pd.read_csv(MV / 'id_metrics.csv')
cmp3 = pd.read_csv(MV / 'paper_comparison_table3.csv')
paper = pd.read_csv(ROOT / 'paper_table2.csv')
pv = paper.pivot(index='method', columns='ood_set', values='paper_auroc')
paper_gap = ((pv['ink_red'] - pv['ink_black']) * 100).reindex(ORDER)
gap['family'] = gap['family'].astype(str)

feat_gap, conf_gap = fam.loc['feature', 'mean_gap_pp'], fam.loc['confidence', 'mean_gap_pp']
diff_gap, diff_lo, diff_hi = (fam.loc['feature', 'feature_minus_confidence_pp'], fam.loc['feature', 'boot_ci_low_pp'],
                              fam.loc['feature', 'boot_ci_high_pp'])
paper_feat = paper_gap[['Mahalanobis', 'KNN', 'GRAM', 'FeatureNorm']].mean()
paper_conf = paper_gap[['MCP', 'ODIN', 'ReAct', 'ViM', 'SHE', 'GradNorm']].mean()
n_crit = int(cmp1['criterion_met'].sum())
sign_ok = cmp1.groupby('method')['gap_sign_matches'].first()
n_sign = int(sign_ok.sum())
sign_names = ', '.join(m for m in ORDER if sign_ok.get(m, False))
b_acc = idm[idm['tag'].str.startswith('fold')]['balanced_accuracy']
b_auc = idm[idm['tag'].str.startswith('fold')]['auc_malignant']
base = idm[idm['tag'].str.startswith('fold')]['always_benign_baseline'].mean()


def g(method):
    return gap.loc[method]


# ------------------------------------------------------------------ figures
def style(ax, xlabel=None):
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)


def fig_h1():
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    y = np.arange(len(ORDER))[::-1]
    for yi, m in zip(y, ORDER):
        ax.plot([g(m).auroc_dissimilar_mean, g(m).auroc_similar_mean], [yi, yi], color='#b5b5b5', lw=2, zorder=1)
    ax.scatter(gap.auroc_similar_mean, y, s=70, color=BLUE, zorder=3, label='red ink (similar)')
    ax.scatter(gap.auroc_dissimilar_mean, y, s=70, color=ORANGE, zorder=3, label='black ink (dissimilar)')
    ax.axvline(0.5, color=MUTED, lw=1, ls=':')
    ax.text(0.505, len(ORDER) - 0.35, 'chance', color=MUTED, fontsize=10, va='bottom')
    ax.axhline(len(ORDER) - 4.5, color='#cfcfcf', lw=1)
    ax.text(0.30, len(ORDER) - 4.2, 'feature-based', color=MUTED, fontsize=10, va='bottom')
    ax.text(0.30, len(ORDER) - 4.8, 'confidence-based', color=MUTED, fontsize=10, va='top')
    ax.set_yticks(y)
    ax.set_yticklabels(ORDER)
    ax.set_xlim(0.28, 0.9)
    style(ax, 'AUROC (higher = artefact detected better), mean over 5 folds')
    ax.legend(loc='lower right', frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / 'h1_dumbbell.png', dpi=200)
    plt.close(fig)


def fig_gap():
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    y = np.arange(len(ORDER))[::-1]
    lo, hi = gap.gap_pp - gap.boot_gap_ci_low_pp, gap.boot_gap_ci_high_pp - gap.gap_pp
    ax.barh(y, gap.gap_pp, height=0.55, color=[FAMILY_COL[f] for f in gap.family], zorder=2)
    ax.errorbar(gap.gap_pp, y, xerr=[lo, hi], fmt='none', ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    ax.scatter(paper_gap, y, marker='D', s=46, color='white', edgecolor=INK, linewidth=1.5, zorder=4)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ORDER)
    style(ax, 'gap = AUROC(red ink) - AUROC(black ink), percentage points')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker='s', ls='', color=BLUE, label='feature-based (ours)'),
                       Line2D([0], [0], marker='s', ls='', color=ORANGE, label='confidence-based (ours)'),
                       Line2D([0], [0], marker='D', ls='', mfc='white', mec=INK, label='paper (Table 2)')],
              loc='lower right', frameon=False, fontsize=11)
    fig.text(0.01, 0.01, 'bars: our mean over 5 folds, whiskers: 95% bootstrap CI over OOD images', fontsize=9,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / 'h2_gap_vs_paper.png', dpi=200)
    plt.close(fig)


def fig_bp1():
    meths = ['Mahalanobis', 'KNN', 'FeatureNorm', 'ODIN']
    prot = {'paper_style': ('tuned on ink test sets (paper style)', BLUE),
            'BP1': ('tuned on colour charts only (BP1)', ORANGE), 'defaults': ('default setting, no tuning', AQUA)}
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    w = 0.26
    x = np.arange(len(meths))
    for k, (key, (label, col)) in enumerate(prot.items()):
        vals = []
        for m in meths:
            sub = bp1[(bp1.method == m) & bp1.protocol.str.startswith(key)]
            vals.append(float(sub.gap_pp.iloc[0]))
        bars = ax.bar(x + (k - 1) * w, vals, w * 0.92, color=col, label=label, zorder=2)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + (1.2 if v >= 0 else -1.2), f'{v:+.0f}', ha='center',
                    va='bottom' if v >= 0 else 'top', fontsize=10, color=INK)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(meths)
    ax.set_ylabel('gap (pp)')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10.5, loc='upper right')
    ax.set_ylim(-18, 46)
    fig.tight_layout()
    fig.savefig(FIG / 'bp1_protocols.png', dpi=200)
    plt.close(fig)


def fig_bp3():
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    series = [('Mahalanobis', 'mahalanobis_module=all', BLUE), ('KNN', 'mahalanobis_module=all n_neighbours=20', AQUA),
              ('FeatureNorm', 'default', ORANGE)]
    for m, cfg, col in series:
        d = bp3[(bp3.method == m) & (bp3.config == cfg)].sort_values('layer_index')
        ax.plot(d.layer_index, d.gap_pp, color=col, lw=2, label=m, zorder=2)
        fc = d[d.layer.str.contains(r'\bfc\b')]
        if len(fc):
            ax.scatter(fc.layer_index, fc.gap_pp, s=60, color=col, zorder=3, edgecolor='white', linewidth=1.2)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel('network module (input -> output); last point = final fc layer (the "default")')
    ax.set_ylabel('gap (pp)')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower left', fontsize=11, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / 'bp3_layers.png', dpi=200)
    plt.close(fig)


def fig_bp4():
    old = bp4[bp4.run.str.startswith('30')].set_index('method').loc[ORDER]
    new = bp4[~bp4.run.str.startswith('30')].set_index('method').loc[ORDER]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    x = np.arange(len(ORDER))
    w = 0.38
    ax.bar(x - w / 2, old.gap_pp, w * 0.92, color=BLUE, label='30 epochs (fold 0)', zorder=2)
    ax.bar(x + w / 2, new.gap_pp, w * 0.92, color=ORANGE, label='100 epochs (fold 0)', zorder=2)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER, rotation=35, ha='right')
    ax.set_ylabel('gap (pp)')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=11, loc='upper right')
    fig.tight_layout()
    fig.savefig(FIG / 'bp4_epochs.png', dpi=200)
    plt.close(fig)


def fig_mvtec():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), sharey=True)
    meths = [m for m in ORDER if m in set(mv.method)]
    y = np.arange(len(meths))[::-1]
    for ax, obj, title in zip(axes, ['pill', 'metal_nut'], ['Pill (red vs yellow ink)', 'Metal nut (black vs blue ink)']):
        d = mv[mv.object == obj].set_index('method').reindex(meths)
        vals = d.gap_pp.fillna(0)
        ax.barh(y, vals, height=0.55, color=[FAMILY_COL[f] if isinstance(f, str) else '#ccc' for f in d.family],
                zorder=2)
        ok = d.boot_gap_ci_low_pp.notna()
        ax.errorbar(vals[ok], y[ok.values], xerr=[(d.gap_pp - d.boot_gap_ci_low_pp)[ok], (d.boot_gap_ci_high_pp - d.gap_pp)[ok]],
                    fmt='none', ecolor=INK, elinewidth=1.1, capsize=2.5, zorder=3)
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(title, fontsize=12, color=INK, loc='left')
        ax.set_xlabel('gap (pp)')
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(meths)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], marker='s', ls='', color=BLUE, label='feature-based'),
                        Line2D([0], [0], marker='s', ls='', color=ORANGE, label='confidence-based')],
               loc='upper right', ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(1.0, 1.0))
    fig.text(0.01, 0.005, 'bars: mean over 10 models, whiskers: 95% bootstrap CI over ink images; GRAM with the class-count fix',
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(FIG / 'mvtec_gaps.png', dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ pptx helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
slide_no = [0]


def rgb(hexstr):
    return RGBColor.from_string(hexstr.lstrip('#').upper())


def text(slide, l, t, w, h, paras, size=18, color=INK, bold=False, bullets=False, anchor=None, align=None,
         space=6, font='Calibri'):
    """paras: list of str or (str, dict(bold=, color=, size=, level=)); returns the textbox"""
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    if anchor:
        tf.vertical_anchor = anchor
    first = True
    for item in paras:
        txt, opt = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        if align:
            p.alignment = align
        p.space_after = Pt(space)
        lvl = opt.get('level', 0)
        runs = txt if isinstance(txt, list) else [(txt, {})]
        for rt, ro in runs:
            r = p.add_run()
            r.text = rt
            r.font.name = font
            r.font.size = Pt(ro.get('size', opt.get('size', size)))
            r.font.bold = ro.get('bold', opt.get('bold', bold))
            r.font.color.rgb = rgb(ro.get('color', opt.get('color', color)))
        if bullets and not opt.get('nobullet'):
            pPr = p._p.get_or_add_pPr()
            marL = int(Inches(0.28 + 0.3 * lvl))
            pPr.set('marL', str(marL))
            pPr.set('indent', str(-int(Inches(0.24))))
            bu = etree.SubElement(pPr, qn('a:buChar'))
            bu.set('char', '•' if lvl == 0 else '–')
    return tb


def new_slide(title, notes=None, kicker=None):
    s = prs.slides.add_slide(BLANK)
    slide_no[0] += 1
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = KTH
    bar.line.fill.background()
    text(s, 0.5, 0.28, 12.3, 0.9, [title], size=28, bold=True, color='#191919', anchor=MSO_ANCHOR.TOP)
    if kicker:
        text(s, 0.5, 1.12, 12.3, 0.4, [kicker], size=15, color=MUTED)
    text(s, 0.5, 7.05, 8, 0.3, [f'Group 30 · DD2610 · The Invisible Gorilla Effect in OOD detection'], size=10,
         color=MUTED)
    text(s, 12.2, 7.05, 0.7, 0.3, [str(slide_no[0])], size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def picture(slide, name, l, t, w=None, h=None):
    kw = {}
    if w:
        kw['width'] = Inches(w)
    if h:
        kw['height'] = Inches(h)
    return slide.shapes.add_picture(str(FIG / name), Inches(l), Inches(t), **kw)


def placeholder(slide, l, t, w, h, heading, hints, owner):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    box.adjustments[0] = 0.03
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xFF, 0xF6, 0xDD)
    box.line.color.rgb = RGBColor(0xF2, 0xA6, 0x00)
    box.line.width = Pt(2)
    box.line.dash_style = MSO_LINE.DASH
    box.shadow.inherit = False
    text(slide, l + 0.2, t + 0.12, w - 0.4, h - 0.2,
         [(f'TO FILL — {owner}', {'bold': True, 'color': '#9a6700', 'size': 14}), (heading, {'bold': True, 'size': 18})]
         + [(x, {'size': 15, 'color': '#444444'}) for x in hints], bullets=False, space=4)


def table(slide, l, t, w, rows, col_w, size=12, header=True, row_h=0.34, bold_first_col=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(l), Inches(t), Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    tblPr = shape._element.graphic.graphicData.tbl.tblPr
    for attr in ('bandRow', 'firstRow'):
        tblPr.set(attr, '0')
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            head = header and i == 0
            c.fill.fore_color.rgb = KTH if head else (RGBColor(0xF4, 0xF6, 0xFA) if i % 2 == 0 else RGBColor(255, 255, 255))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = 'Calibri'
            r.font.size = Pt(size)
            r.font.bold = head or (bold_first_col and j == 0)
            r.font.color.rgb = RGBColor(255, 255, 255) if head else rgb(INK)
    return shape


def pm(x, d=1):
    return f'{x:+.{d}f}'


def build():
    fig_h1(); fig_gap(); fig_bp1(); fig_bp3(); fig_bp4(); fig_mvtec()

    # 1 title
    s = prs.slides.add_slide(BLANK)
    slide_no[0] += 1
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = KTH; bg.line.fill.background()
    text(s, 0.8, 1.5, 11.7, 1.8, ['Is the Gorilla Still Invisible?'], size=46, bold=True, color='#ffffff')
    text(s, 0.8, 2.6, 11.7, 1.4, ['Reproducing, stress-testing and extending colour-similarity bias in OOD detection'],
         size=26, color='#dce8fa')
    text(s, 0.8, 4.3, 11.7, 1.6, [
        'Paper: Anthony, Liang, Warr, Kamnitsas — "The Invisible Gorilla Effect in Out-of-distribution Detection" (CVPR 2026)',
        'Group 30: Harshit Poddar · Selsabeel Mohamed · Parniansadat Razavipour',
        'DD2610 Deep Learning, Advanced Course — KTH, HT 2026'], size=18, color='#ffffff', space=8)
    text(s, 0.8, 6.5, 11.7, 0.5, [f'Code, results, models: {REPO_URL}'], size=16, color='#dce8fa')
    s.notes_slide.notes_text_frame.text = ('Group of three. We reproduce the paper with the authors code (Part I), reproduce it with an '
                                           'LLM from the paper only (Part II), run best-practice checks (Part III) and extend it (Part IV).')

    # 2 the paper
    s = new_slide('The paper in one slide: the "invisible gorilla" effect',
                  notes='In the famous experiment people counting basketball passes miss a gorilla. The paper shows OOD detectors '
                        'behave the same way: artefacts that look like what the model attends to are caught, dissimilar ones are missed.')
    text(s, 0.5, 1.3, 7.2, 5.4, [
        ('An out-of-distribution (OOD) detector gives each input a score and flags inputs unlike the training data.', {}),
        ('Claim: detectors find an artefact more easily when it looks like the part of the image the model focuses on '
         '(its region of interest, ROI) — and miss artefacts that look different.', {'bold': True}),
        ('On skin images the ROI is the red-brown lesion: red ink is "similar", black / green / purple ink is "dissimilar".', {}),
        ('Summary number: gap Δ = AUROC(similar) − AUROC(dissimilar), in percentage points.', {}),
        ('Feature-based detectors (Mahalanobis, KNN, GRAM, …) are claimed to be hit harder than confidence-based ones '
         '(MCP, ODIN, ReAct, ViM, …).', {}),
        ('Benchmarks: ISIC skin lesions (ink, colour charts), MVTec AD (metal nut, pill), CheXpert (synthetic squares).', {})],
         size=19, bullets=True, space=10)
    for k, (head, sub, col) in enumerate([('model looks at', 'red-brown lesion', '#8c3b2b'),
                                          ('red ink  (similar)', 'detected better', BLUE),
                                          ('black ink  (dissimilar)', 'missed more often', ORANGE)]):
        top = 1.6 + k * 1.75
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.3), Inches(top), Inches(4.5), Inches(1.4))
        b.fill.solid(); b.fill.fore_color.rgb = rgb(col); b.line.fill.background(); b.shadow.inherit = False
        text(s, 8.4, top + 0.18, 4.3, 1.1, [(head, {'bold': True, 'size': 22, 'color': '#ffffff'}),
                                            (sub, {'size': 18, 'color': '#ffffff'})], align=PP_ALIGN.CENTER)

    # 3 plan
    s = new_slide('Our plan: three claims, four parts', kicker='Target grade: Excellent (B–A)',
                  notes='H1 and H2 are tested on ISIC, H3 on MVTec. Parts I and III are Selsabeel, Part II Harshit, Part IV Parnian.')
    table(s, 0.5, 1.7, 7.0, [
        ['Claim (from the paper)', 'Where tested'],
        ['H1  Mahalanobis detects red ink better than black ink', 'ISIC ink'],
        ['H2  Feature-based methods lose more on dissimilar artefacts than confidence-based', 'ISIC ink'],
        ['H3  The effect also appears on MVTec (metal nut, pill)', 'MVTec AD']],
          [5.3, 1.7], size=14, row_h=0.75)
    table(s, 7.9, 1.7, 4.9, [
        ['Part', 'What', 'Who'],
        ['I', 'Reproduction with the authors\' code', 'Selsabeel (MVTec runs too)'],
        ['II', 'LLM reproduction from the paper only', 'Harshit'],
        ['III', 'Best-practice checks BP1–BP4', 'Selsabeel'],
        ['IV', 'Extensions Ext1–Ext3', 'Parnian']], [0.6, 2.7, 1.6], size=13, row_h=0.62)
    text(s, 0.5, 5.3, 12.3, 1.4, [
        'Metrics: AUROC (ID positive), AURC and FPR@TPR80 (as in the paper) and the gap Δ.',
        'Success criterion (proposal): AUROC within the paper\'s 95% CI or within 3 pp, and the sign of Δ matches.'],
         size=16, bullets=True)

    # 4 setup
    s = new_slide('Setup and where we differ from the paper', kicker='Reductions are justified by the grading guide (Note 1: limited compute)',
                  notes='Training: AdamW lr 1e-4, wd 0.01 passed explicitly on the command line because the config value is not read by the optimiser.')
    table(s, 0.5, 1.7, 12.3, [
        ['', 'Paper', 'Ours'],
        ['Model / optimiser', 'ResNet-18 from scratch, AdamW lr 1e-4, wd 0.01, batch 256', 'same'],
        ['ISIC training', '600 epochs, 25 runs (5 repeats × 5 folds)', '30 epochs, 5 runs (1 per fold) + one 100-epoch run (BP4)'],
        ['ISIC ID images', '31,582 artefact-free images', '18,649 (collection 70 capped at 2,000: the full set is ~100 GB)'],
        ['ISIC OOD images', 'red / green / purple / black ink, colour charts',
         'red 23, black 824, green 25 ink; red 321 / blue 400 charts (no purple)'],
        ['MVTec', '25 runs per object', '20 models (2 repeats × 5 folds × pill, metal nut), 600 epochs'],
        ['OOD methods', '40 (10 on MVTec)', '10: MCP, ODIN, ReAct, ViM, SHE, GradNorm, Mahalanobis, KNN, FeatureNorm, GRAM'],
        ['Setting choice', 'best setting per method and artefact, on the test data', 'same ("paper style") plus BP1: chart-tuned']],
          [2.3, 4.7, 5.3], size=13, row_h=0.55, bold_first_col=True)
    text(s, 0.5, 6.5, 12.3, 0.5, [f'ID task is learned: balanced accuracy {b_acc.min():.2f}–{b_acc.max():.2f}, AUC '
                                  f'{b_auc.min():.2f}–{b_auc.max():.2f} on all folds (always-benign accuracy {base:.2f}).'],
         size=16, color=MUTED)

    # 5 H1
    s = new_slide('H1: feature-based detectors catch red ink far better than black ink',
                  notes=f'Mahalanobis relative gap: ours {g("Mahalanobis").gap_pp/ (g("Mahalanobis").auroc_dissimilar_mean*100)*100:.0f}% '
                        'higher AUROC on red vs black; the paper abstract says 31.5%.')
    m, k, gr = g('Mahalanobis'), g('KNN'), g('GRAM')
    text(s, 0.5, 1.3, 5.2, 5.6, [
        ([(f'Mahalanobis: AUROC {m.auroc_similar_mean:.2f} (red) vs {m.auroc_dissimilar_mean:.2f} (black)', {'bold': True})], {}),
        (f'gap {pm(m.gap_pp)} pp, 95% CI [{m.boot_gap_ci_low_pp:.1f}, {m.boot_gap_ci_high_pp:.1f}]', {'level': 1, 'size': 16}),
        (f'KNN {pm(k.gap_pp)} pp [{k.boot_gap_ci_low_pp:.1f}, {k.boot_gap_ci_high_pp:.1f}]; GRAM {pm(gr.gap_pp)} pp '
         f'[{gr.boot_gap_ci_low_pp:.1f}, {gr.boot_gap_ci_high_pp:.1f}]', {}),
        (f'Positive on {int(m.gap_sign_positive_folds)} of 5 folds; exact Wilcoxon p = {m.wilcoxon_p_one_sided_exact:.3f} '
         f'(one-sided; the smallest p possible with 5 folds)', {}),
        (f'Paper: Mahalanobis {pm(paper_gap["Mahalanobis"])} pp. Same direction, but our gap is larger because '
         f'our black-ink AUROC is much lower ({m.auroc_dissimilar_mean:.2f} vs {pv.loc["Mahalanobis","ink_black"]:.2f}).', {}),
        ('Verdict: H1 supported in direction, not in size.', {'bold': True, 'color': '#0b6b3a'})],
         size=18, bullets=True, space=9)
    picture(s, 'h1_dumbbell.png', 5.9, 1.25, w=7.1)

    # 6 H2
    s = new_slide('H2: the effect is a feature-based phenomenon',
                  notes='Confidence-based gaps in our runs are slightly negative; the paper has small positive values (about +1 to +4 pp). FeatureNorm is the clearest miss.')
    text(s, 0.5, 1.3, 5.2, 5.6, [
        (f'Mean gap: feature-based {pm(feat_gap)} pp vs confidence-based {pm(conf_gap)} pp', {'bold': True}),
        (f'Difference {diff_gap:.1f} pp, bootstrap CI [{diff_lo:.1f}, {diff_hi:.1f}]', {'level': 1, 'size': 16}),
        (f'Paper: about {paper_feat - paper_conf:.0f} pp (feature {paper_feat:+.1f}, confidence {paper_conf:+.1f}) — same direction, ours larger', {}),
        ('Not reproduced: FeatureNorm (paper +22 pp, ours −3 pp) and the small positive gaps of the confidence-based methods', {}),
        ('Verdict: H2 supported.', {'bold': True, 'color': '#0b6b3a'})],
         size=18, bullets=True, space=9)
    picture(s, 'h2_gap_vs_paper.png', 5.9, 1.25, w=7.1)

    # 7 table
    s = new_slide('How close are the numbers to the paper?',
                  kicker=f'AUROC criterion (within CI or ±3 pp) met in {n_crit} of 20 cells; gap sign matches for {n_sign} of 10 methods ({sign_names})',
                  notes='Absolute numbers are lower than the paper, mostly on black ink. Reasons we think likely (untested): 30 vs 600 epochs, 18.6k vs 31.6k images, '
                        '5 vs 25 runs, our dissimilar group is black only (paper: green+purple+black), 23 red-ink images.')
    rows = [['Method', 'Red ink: paper', 'ours', 'Black ink: paper', 'ours', 'Gap: paper', 'ours']]
    for mth in ORDER:
        rows.append([mth, f'{pv.loc[mth, "ink_red"]*100:.1f}', f'{g(mth).auroc_similar_mean*100:.1f}',
                     f'{pv.loc[mth, "ink_black"]*100:.1f}', f'{g(mth).auroc_dissimilar_mean*100:.1f}',
                     pm(paper_gap[mth]), pm(g(mth).gap_pp)])
    table(s, 0.5, 1.75, 12.3, rows, [2.4, 1.9, 1.5, 2.0, 1.5, 1.6, 1.4], size=13, row_h=0.4, bold_first_col=True)
    text(s, 0.5, 6.3, 12.3, 0.7, ['AUROC in %, gap in percentage points. Paper: Table 2, ink columns (25 seeds, best setting). '
                                  'Ours: mean over 5 folds, best setting per ink set.'], size=13, color=MUTED)

    # 8 MVTec
    s = new_slide('H3: on MVTec the effect is not clearly feature-based',
                  notes='Metal nut: gap for most methods; pill: about zero for nearly all and the classifiers are weak (balanced accuracy 0.29-0.47). '
                        'Roles follow the supplementary, Table 18 (metal nut: black similar, blue dissimilar); swapping them flips the signs (sensitivity table in outputs/mvtec).')
    gp = cmp3[cmp3.group == 'gap_pp']
    n3_nut = int(gp[gp.object == 'metal_nut'].gap_sign_matches.sum())
    n3_pill = int(gp[gp.object == 'pill'].gap_sign_matches.sum())
    nut = mvid[mvid.object == 'metal_nut']
    pill = mvid[mvid.object == 'pill']
    ff = mvf.set_index('family')
    text(s, 0.5, 1.3, 4.6, 5.6, [
        ('20 models (2 repeats × 5 folds × 2 objects), 600 epochs; OOD = 16 / 18 hand-annotated ink images', {}),
        (f'Metal nut classifier is fine (balanced acc. {nut.balanced_accuracy.min():.2f}–{nut.balanced_accuracy.max():.2f}); '
         f'pill is weak ({pill.balanced_accuracy.min():.2f}–{pill.balanced_accuracy.max():.2f}): pill results are not reliable', {'bold': True}),
        (f'Mean gap: feature-based {ff.loc["feature","mean_delta_pp"]:+.1f} pp vs confidence-based {ff.loc["confidence","mean_delta_pp"]:+.1f} pp '
         f'(difference {ff.loc["feature","feature_minus_confidence_pp"]:+.1f} pp, CI [{ff.loc["feature","boot_ci_low_pp"]:.1f}, {ff.loc["feature","boot_ci_high_pp"]:.1f}])', {}),
        (f'Paper Table 3 (5 shared methods): gap sign matches on {n3_nut} of 5 for metal nut, {n3_pill} of 5 for pill', {}),
        ('GRAM is re-run with the class-count fix; it now covers both objects but stays below 0.5 AUROC on both', {}),
        ('Verdict: H3 not supported. A gap exists on metal nut (as in the paper) but for confidence-based methods too', {'bold': True, 'color': '#a33a00'})],
         size=16, bullets=True, space=7)
    picture(s, 'mvtec_gaps.png', 5.3, 1.3, w=7.7)

    # 9 findings
    s = new_slide('What the paper and the released code do not tell you',
                  notes='ViM: ViM.py returns exp(virtual logit)/(sum exp(logits)+exp(virtual logit)) = probability of the virtual OOD class, high means OOD. GRAM and KNN negate theirs. '
                        'We flip the sign offline; raw scores are untouched. The paper statements about metal-nut colours and the abstract 31.5% should be checked against the PDF.')
    vim = g('ViM')
    text(s, 0.5, 1.3, 12.3, 5.6, [
        ([('A sign bug in the released ViM code. ', {'bold': True}),
          ('It returns the probability of the "virtual OOD class" (high = OOD) but the evaluator assumes high = in-distribution, so every ViM AUROC is '
           f'inverted. Corrected offline: ISIC ViM gap +6.0 → {pm(vim.gap_pp)} pp; MVTec feature-minus-confidence +2.1 → -1.2 pp (before the GRAM fix).', {})], {}),
        ([('A class-count bug in the released GRAM code. ', {'bold': True}),
          ("GRAM.py never passes num_classes, so it only uses the first 2 classes (fine for ISIC; MVTec pill has 5, metal nut 4). "
           "Fixed and re-run: pill gap +16.6 → +15.5 pp, metal nut now runs (-2.7 pp); GRAM stays below 0.5 AUROC on MVTec. "
           "With batch size 64 it also crashes on metal nut; the authors' default of 32 avoids that.", {})], {}),
        ([('MVTec is only half released. ', {'bold': True}),
          ('The repo has the ink lists and a config but no CSV builder and no annotation handling; the config mixes "color" and "colour" and repeats class names. '
           'We rebuilt it (mvtec_build_csv.py).', {})], {}),
        ([('Training budget is ambiguous. ', {'bold': True}),
          ('The supplementary says 600 optimisation "steps" with milestones in "epochs"; the code trains 600 epochs, and the config weight decay is not read by the optimiser.', {})], {}),
        ([('Settings are chosen on the test sets. ', {'bold': True}),
          ('Best setting per method and artefact, reported on the same images — optimistic (BP1). The abstract\'s "31.5% higher AUROC" is not directly visible in Table 2 '
           f'(Mahalanobis {pm(paper_gap["Mahalanobis"])} pp, about 21% relative).', {})], {}),
        ([('Two proposal methods were replaced. ', {'bold': True}),
          ('MC-Dropout and Deep Ensemble need extra training; we used SHE and GradNorm instead.', {})], {})],
         size=16, bullets=True, space=8)

    # 10 BP1
    s = new_slide('BP1: tune on colour charts, test on ink',
                  notes='Paper-style picks a different Mahalanobis layer for red (layer4.0.conv1) and black ink (fc), which flatters the gap.')
    def b1(m_, key):
        return float(bp1[(bp1.method == m_) & bp1.protocol.str.startswith(key)].gap_pp.iloc[0])
    text(s, 0.5, 1.3, 5.2, 5.6, [
        ('The paper chooses each method\'s best setting per artefact using the test images. We choose one setting on colour charts only and apply it unchanged to ink', {}),
        (f'Mahalanobis {pm(b1("Mahalanobis","BP1"))} pp (BP1) vs {pm(b1("Mahalanobis","paper"))} (paper style); KNN {pm(b1("KNN","BP1"))} vs {pm(b1("KNN","paper"))}: the conclusion survives', {'bold': True}),
        (f'Without tuning (last layer) Mahalanobis shows only {pm(b1("Mahalanobis","defaults"))} pp: the effect depends on the layer', {}),
        ('Paper-style tuning picks different layers for red and black ink, which flatters the gap', {})],
         size=18, bullets=True, space=10)
    picture(s, 'bp1_protocols.png', 5.9, 1.3, w=7.1)

    # 11 BP2
    s = new_slide('BP2: is it statistically solid?',
                  notes='With 5 folds the smallest exact two-sided Wilcoxon p is 0.0625, one-sided 0.031. Confidence-based CIs include 0.')
    rows = [['Method', 'Gap (pp)', '95% bootstrap CI', 'Folds with gap > 0', 'Wilcoxon p (one-sided)']]
    for mth in ['Mahalanobis', 'KNN', 'GRAM', 'FeatureNorm', 'MCP', 'ViM']:
        r = g(mth)
        rows.append([mth, pm(r.gap_pp), f'[{r.boot_gap_ci_low_pp:.1f}, {r.boot_gap_ci_high_pp:.1f}]',
                     f'{int(r.gap_sign_positive_folds)} / 5', f'{r.wilcoxon_p_one_sided_exact:.3f}'])
    table(s, 0.5, 1.5, 12.3, rows, [2.4, 1.8, 3.0, 2.6, 2.5], size=15, row_h=0.5, bold_first_col=True)
    text(s, 0.5, 5.2, 12.3, 1.7, [
        'Bootstrap over OOD images matters because the red-ink set has only 23 images; the CIs are wide but exclude 0 for Mahalanobis, KNN and GRAM.',
        'With 5 folds the exact Wilcoxon test cannot go below p = 0.031 (one-sided) / 0.0625 (two-sided): a limit of the design, not of the effect.',
        'Fold-to-fold spread of the gap reaches about 15 pp for ReAct and SHE, so single-run numbers for these are unreliable.'],
         size=16, bullets=True, space=8)

    # 12 BP3
    sub = bp3[bp3.method == 'Mahalanobis']
    sub_knn = bp3[(bp3.method == 'KNN')]
    sub_fn = bp3[bp3.method == 'FeatureNorm']
    s = new_slide('BP3: the gap across every layer, not only the best one',
                  notes='The final fc layer is what a default evaluation would use.')
    text(s, 0.5, 1.3, 5.2, 5.6, [
        (f'Mahalanobis: gap is positive in all {len(sub)} layers (median {sub.gap_pp.median():+.0f} pp, range {sub.gap_pp.min():+.0f} to {sub.gap_pp.max():+.0f})', {}),
        (f'Only the final fc layer — the default — gives almost no gap ({sub[sub.layer.str.contains("fc")].gap_pp.iloc[0]:+.1f} pp)', {'bold': True}),
        (f'KNN: positive in all {len(sub_knn)} (layer, k) settings, {sub_knn.gap_pp.min():+.0f} to {sub_knn.gap_pp.max():+.0f} pp', {}),
        (f'FeatureNorm: negative in all {len(sub_fn)} layers ({sub_fn.gap_pp.min():+.0f} to {sub_fn.gap_pp.max():+.0f} pp): we do not reproduce its positive gap', {})],
         size=18, bullets=True, space=10)
    picture(s, 'bp3_layers.png', 5.9, 1.3, w=7.1)

    # 13 BP4
    o30 = bp4[bp4.run.str.startswith('30')].set_index('method')
    o100 = bp4[~bp4.run.str.startswith('30')].set_index('method')
    s = new_slide('BP4: does our 30-epoch shortcut change the conclusion?',
                  notes='Single run on fold 0 compared with fold 0 of the 30-epoch runs; confidence-based changes are within fold-to-fold spread.')
    text(s, 0.5, 1.3, 5.2, 5.6, [
        (f'One 100-epoch run (fold 0, seed 200): balanced accuracy {o100.id_balanced_accuracy.iloc[0]:.3f} vs {o30.id_balanced_accuracy.iloc[0]:.3f} at 30 epochs', {}),
        (f'Feature-based gaps stay large: Mahalanobis {o30.loc["Mahalanobis","gap_pp"]:+.0f} → {o100.loc["Mahalanobis","gap_pp"]:+.0f}, '
         f'KNN {o30.loc["KNN","gap_pp"]:+.0f} → {o100.loc["KNN","gap_pp"]:+.0f}, GRAM {o30.loc["GRAM","gap_pp"]:+.0f} → {o100.loc["GRAM","gap_pp"]:+.0f} pp', {'bold': True}),
        (f'Confidence-based gaps change sign (e.g. ReAct {o30.loc["ReAct","gap_pp"]:+.0f} → {o100.loc["ReAct","gap_pp"]:+.0f}) but their fold-to-fold spread is as large: one run cannot say', {}),
        ('Conclusion: the main finding does not depend on the 30-epoch shortcut', {'bold': True, 'color': '#0b6b3a'})],
         size=18, bullets=True, space=10)
    picture(s, 'bp4_epochs.png', 5.9, 1.3, w=7.1)

    # 14 Part II
    s = new_slide('Part II: LLM reproduction from the paper only', kicker='Harshit',
                  notes='Material is on branch main under part2/ (sandbox, prompts, logs, runs, JPlag report).')
    placeholder(s, 0.5, 1.7, 12.3, 5.0, 'Replace this box with the Part II slides', [
        '• Setup: isolated Docker sandbox, what the LLM could / could not see, prompt rules',
        '• What the LLM built: pipeline, training, 5 OOD scores; how many manual fixes, which details the paper left out',
        '• Results vs Part I (AUROC and gap per method, same splits): table or figure',
        '• Contamination check: JPlag similarity between the LLM code and the authors\' code',
        '• What went well / badly. Files: part2/ (prompts, logs, runs/results_partII.csv, jplag_report/)'], 'Harshit')

    # 15-17 Part IV
    exts = [('Ext1: ImageNet-pretrained backbone', 'Does the gap survive when the model is pretrained?',
             ['Method: fine-tune an ImageNet ResNet-18 on the same folds and seeds as Part I',
              'Result: gap and ID accuracy vs Part I (figure: gap per method, scratch vs pretrained)',
              'Takeaway: one sentence, with confidence intervals']),
            ('Ext2: hue vs lightness vs size', 'Which colour property drives the effect, and does CIEDE2000 predict AUROC better than RGB distance?',
             ['Method: recolouring tool at fixed CIELAB lightness, synthetic artefacts, pilot levels so detection does not saturate',
              'Result: AUROC vs hue / lightness / size; R² of CIEDE2000 vs RGB distance',
              'Takeaway: one sentence']),
            ('Ext3 (stretch): epistemic score', 'Does an ensemble-based epistemic score (mutual information over the 5 seeds) behave differently?',
             ['Method: use the 5 Part I checkpoints (outputs/part1_runs, release part1-models) as an ensemble',
              'Result: AUROC vs gap, compared with the paper\'s Fig. 4b',
              'Takeaway, or delete this slide if it was not done'])]
    for title, q, hints in exts:
        s = new_slide(f'Part IV — {title}', kicker='Parnian')
        placeholder(s, 0.5, 1.7, 12.3, 5.0, q, hints + ['Re-use the Part I fold CSVs (data/ISIC/folds/) and checkpoints so the comparison is fair'], 'Parnian')

    # 18 compute + related + impact
    s = new_slide('Compute, related work and broader impact', kicker='Bonus-point items — whole group',
                  notes='Compute numbers are measured on Kaggle GPUs; the 600-epoch ISIC estimate is extrapolated from 225 s/epoch.')
    table(s, 0.5, 1.7, 6.3, [
        ['Item', 'Measured / estimated'],
        ['ISIC training', '225 s/epoch → 1 h 52 min per 30-epoch model'],
        ['ISIC evaluation (41 settings)', '≈ 25–35 min per model'],
        ['MVTec', '≈ 53 min per model incl. evaluation (600 epochs)'],
        ['Our total', '≈ 35 GPU-hours (Kaggle)'],
        ['Paper protocol, ISIC', '≈ 37 GPU-h per model × 25 ≈ 940 GPU-h (extrapolated)']], [2.4, 3.9], size=13, row_h=0.55)
    placeholder(s, 7.1, 1.7, 5.7, 2.4, 'Related work', ['3–4 recent OOD-detection / bias papers (CVPR, ICML, NeurIPS, …) and how this paper differs'], 'group')
    placeholder(s, 7.1, 4.3, 5.7, 2.4, 'Broader impact', ['Medical and industrial uses: what a missed "gorilla" artefact means'], 'group')

    # 19 conclusions
    s = new_slide('Conclusions',
                  notes='Fill the Part II and Part IV rows when those slides are done.')
    table(s, 0.5, 1.5, 12.3, [
        ['Claim / check', 'Result', 'Status'],
        ['H1 Mahalanobis: red ≫ black ink', f'{pm(g("Mahalanobis").gap_pp)} pp (paper +13.3); direction yes, size no', 'supported (direction)'],
        ['H2 feature-based hit harder', f'difference {diff_gap:.0f} pp, CI [{diff_lo:.0f}, {diff_hi:.0f}] (paper ≈ 13)', 'supported'],
        ['H3 effect on MVTec', 'gap on metal nut for most methods, none on pill; not specific to feature-based', 'not supported'],
        ['BP1 tuning on charts', 'conclusion survives for Mahalanobis, KNN; default layer hides the effect', 'done'],
        ['BP2–BP4', 'CIs / Wilcoxon, all layers, 100 vs 30 epochs: main finding robust', 'done'],
        ['Part II: LLM reproduction', 'see Harshit\'s slides', 'TO FILL'],
        ['Part IV: extensions', 'see Parnian\'s slides', 'TO FILL']], [3.6, 6.4, 2.3], size=14, row_h=0.62, bold_first_col=True)
    text(s, 0.5, 6.5, 12.3, 0.5, ['The qualitative effect reproduces for feature-based methods on ISIC; absolute numbers and MVTec do not.'],
         size=17, bold=True, color='#0b3d91')

    # 20 limitations
    s = new_slide('Limitations')
    text(s, 0.5, 1.4, 12.3, 5.4, [
        '30 epochs instead of 600, 18.6k of 31.6k ID images, 5 runs instead of 25, 10 of 40 methods',
        'Red ink has only 23 images; purple ink and most chart colours are not evaluated; our "dissimilar" ink is black only (the paper also uses green and purple)',
        'With 5 folds the smallest possible exact Wilcoxon p is 0.031 (one-sided)',
        'MVTec: tiny OOD sets (6–12 images per colour), weak pill classifiers, GRAM below 0.5 AUROC on both objects',
        'MC-Dropout and Deep Ensemble replaced by SHE and GradNorm; MVTec ID set built by us (the authors\' CSV builder is not released)',
        'BP4 is one run on one fold; the ViM fix is a sign flip applied offline; GRAM was re-run with the class-count fix'], size=19, bullets=True, space=12)

    # 21 repo
    s = new_slide('Reproduce it', kicker=REPO_URL,
                  notes='Everything runs from Kaggle notebooks in notebooks/. Checkpoints are GitHub release assets.')
    text(s, 0.5, 1.6, 12.3, 5.2, [
        ('Branch main: pipeline (build_full_csv.py, run_fold_training.py, run_ood_eval.py, aggregate_results.py), MVTec (mvtec_*.py), Part II (part2/)', {}),
        ('notebooks/: standalone Kaggle notebooks (00 data build, 01 folds, 02 BP4, 03 aggregate, 10–12 MVTec, 06 recover)', {}),
        ('Results: outputs/part1/ (ISIC tables, figures), outputs/mvtec/, raw scores in outputs/part1_runs/ and outputs/mvtec_runs/', {}),
        ('Models: GitHub releases part1-models (6 ISIC checkpoints) and mvtec-models (20)', {}),
        ('This deck: python docs/make_deck.py rebuilds every figure and number from the result CSVs', {}),
        ('Fold lists: data/ISIC/folds/fold_0..4.csv', {})], size=18, bullets=True, space=11)

    out = ROOT / 'docs' / 'Group30_InvisibleGorilla.pptx'
    prs.save(out)
    print('wrote', out, f'({slide_no[0]} slides)')


if __name__ == '__main__':
    build()
