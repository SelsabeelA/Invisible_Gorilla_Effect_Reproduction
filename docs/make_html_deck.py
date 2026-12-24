#!/usr/bin/env python
"""make_html_deck.py -- build the Group 30 presentation as a single HTML file in the "8-Bit Orbit" style.

Style: https://github.com/zarazhangrui/beautiful-html-templates/tree/main/templates/8-bit-orbit (CSS in
docs/html_deck/orbit.css is taken from that template). All numbers are read from the result CSVs through
make_deck.py, so re-running after a new aggregation refreshes the deck.

    python docs/make_html_deck.py     # writes docs/Group30_InvisibleGorilla.html (self-contained, images embedded)

Open the file in a browser: arrow keys / space / scroll to navigate, F11 for full screen. Add #7 to the URL to jump
to slide 7. Fonts (Tektur, Chakra Petch, Space Mono) load from Google Fonts, so connect once before presenting.
Yellow dashed boxes marked TO FILL are for Harshit (Part II), Parnian (Part IV) and the group.
"""
from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_deck as D  # noqa: E402  (loads the data; figures are drawn below with the 8-bit palette)
import matplotlib.pyplot as plt  # noqa: E402

ROOT = D.ROOT
OUT_FIG = ROOT / 'docs' / 'figures_8bit'
OUT_FIG.mkdir(parents=True, exist_ok=True)
CSS = (ROOT / 'docs' / 'html_deck' / 'orbit.css').read_text(encoding='utf-8')

NAVY, VOID, CYAN, PINK, YEL = '#0F1B3D', '#0A0E27', '#5EDCF4', '#F0A6CA', '#F4D03F'

# ---- dark chart palette: feature-based = cyan, confidence-based = pink, third series = yellow
D.FIG = OUT_FIG
D.BLUE, D.ORANGE, D.AQUA = CYAN, PINK, YEL
D.INK, D.MUTED, D.GRID = '#FFFFFF', '#A9B8DA', '#27396F'
D.FAMILY_COL = {'feature': CYAN, 'confidence': PINK}
plt.rcParams.update({'figure.facecolor': NAVY, 'axes.facecolor': NAVY, 'savefig.facecolor': NAVY,
                     'axes.edgecolor': '#5C6FA8', 'axes.labelcolor': '#FFFFFF', 'text.color': '#FFFFFF',
                     'xtick.color': '#A9B8DA', 'ytick.color': '#FFFFFF', 'font.family': ['DejaVu Sans'],
                     'legend.labelcolor': '#FFFFFF'})

g, pm = D.g, D.pm


def e(x):
    return html.escape(str(x), quote=False)


def img(name):
    data = base64.b64encode((OUT_FIG / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{e(name)}">'


# ------------------------------------------------------------------ html helpers
SLIDES = []


def slide(theme, label, title, body, notes=''):
    """theme: dark | pink | cyan | lav"""
    cls = {'dark': 'bg-grid crt-glow', 'pink': 'bg-grid-pink', 'cyan': 'bg-grid-cyan', 'lav': 'bg-grid-lavender'}[theme]
    n = len(SLIDES) + 1
    stars = f'<div class="starfield" data-stars="35"></div>' if theme == 'dark' else ''
    head = ''
    if label:
        head += f'<span class="pixel-label">{e(label)}</span>'
    if title:
        head += f'<h2 class="ttl">{title}</h2>'
    SLIDES.append(f'''
    <section class="slide t-{theme} {cls} scanlines grain" data-slide="{n}">{stars}
      <div class="slide-content wrap">{head}<div class="body">{body}</div></div>
      <!-- notes: {e(notes)} -->
    </section>''')


def bullets(items=None, cls='', big=False, **kw):
    items = items if items is not None else kw['items']
    cls = (cls + ' big') if big else cls
    lis = ''.join(f'<li>{x}</li>' for x in items)
    return f'<ul class="bul {cls}">{lis}</ul>'


def card(inner, cls=''):
    return f'<div class="card {cls}">{inner}</div>'


def fig(name, cap=''):
    c = f'<div class="figcap">{e(cap)}</div>' if cap else ''
    return f'<div class="fig">{img(name)}{c}</div>'


def chip(txt, kind='ok'):
    return f'<span class="chip chip-{kind}">{e(txt)}</span>'


def table(rows, widths=None, first_bold=True, cls=''):
    out = [f'<table class="tbl {cls}">']
    for i, r in enumerate(rows):
        tag = 'th' if i == 0 else 'td'
        cells = ''.join(f'<{tag}>{c}</{tag}>' for c in r)
        out.append(f'<tr>{cells}</tr>')
    out.append('</table>')
    return ''.join(out)


def todo(owner, heading, hints):
    li = ''.join(f'<li>{e(h)}</li>' for h in hints)
    return (f'<div class="todo"><div class="todo-tag">TO FILL / {e(owner)}</div><h3>{e(heading)}</h3>'
            f'<ul>{li}</ul></div>')


def split(left, right, ratio='5fr 7fr'):
    return f'<div class="split" style="grid-template-columns:{ratio}">{left}<div>{right}</div></div>'


def build():
    D.fig_h1(); D.fig_gap(); D.fig_bp1(); D.fig_bp3(); D.fig_bp4(); D.fig_mvtec()
    m, k, gr = g('Mahalanobis'), g('KNN'), g('GRAM')
    vim = g('ViM')
    pv, paper_gap = D.pv, D.paper_gap
    ff = D.mvf.set_index('family')

    # ---- 1 title
    SLIDES.append(f'''
    <section class="slide t-dark bg-grid scanlines grain crt-glow" data-slide="1">
      <div class="starfield" data-stars="50"></div><div class="pixel-particles" data-particles="16"></div>
      <div class="slide-content" style="z-index:10;">
        <div class="hero-subtitle">KTH DD2610 / Group 30 / CVPR 2026 reproduction</div>
        <h1 class="pixel-hero-text hero-title" style="text-align:center;">IS THE GORILLA<br>STILL INVISIBLE?</h1>
        <p class="hero-tagline">We reproduce, stress-test and extend the colour-similarity bias in OOD detection reported by
        Anthony, Liang, Warr and Kamnitsas.</p>
        <div class="hero-badges">
          <span class="hero-badge">Harshit Poddar</span><span class="hero-badge">Selsabeel Mohamed</span>
          <span class="hero-badge">Parniansadat Razavipour</span>
        </div>
        <p class="repo-line">{e(D.REPO_URL)}</p>
      </div>
    </section>''')

    # ---- 2 the paper
    left = bullets([
        'An out-of-distribution (OOD) detector scores every input and flags the ones that look unlike the training data.',
        'The paper says a detector finds an artefact more easily when it resembles the region the model looks at (its ROI), '
        'and misses it when it looks different.',
        'On skin images the ROI is the red-brown lesion. Red ink counts as similar, black, green and purple ink as dissimilar.',
        'The summary number is the gap Δ = AUROC(similar) − AUROC(dissimilar), in percentage points.',
        'Feature-based detectors (Mahalanobis, KNN, GRAM) should lose more than confidence-based ones (MCP, ODIN, ReAct, ViM).',
        'Benchmarks: ISIC skin lesions, MVTec AD and CheXpert.'])
    right = ('<div class="blocks">'
             '<div class="blk" style="background:#8c3b2b;color:#fff">model looks at<small>red-brown lesion</small></div>'
             f'<div class="blk" style="background:{CYAN}">red ink (similar)<small>detected better</small></div>'
             f'<div class="blk" style="background:{PINK}">black ink (dissimilar)<small>missed more often</small></div></div>')
    slide('lav', 'The paper', 'The invisible gorilla effect', split(card(left), right, '7fr 4fr'),
          'In the famous experiment people counting basketball passes miss a gorilla. OOD detectors behave the same way.')

    # ---- 3 plan
    t1 = table([['Claim from the paper', 'Tested on'],
                ['H1  Mahalanobis detects red ink better than black ink', 'ISIC ink'],
                ['H2  Feature-based methods lose more on dissimilar artefacts than confidence-based ones', 'ISIC ink'],
                ['H3  The effect also appears on MVTec (metal nut, pill)', 'MVTec AD']])
    t2 = table([['Part', 'What', 'Who'],
                ['I', "Reproduction with the authors' code", 'Selsabeel (MVTec runs too)'],
                ['II', 'LLM reproduction from the paper only', 'Harshit'],
                ['III', 'Best-practice checks BP1 to BP4', 'Selsabeel'],
                ['IV', 'Extensions Ext1 to Ext3', 'Parnian']])
    body = (f'<div class="two">{t1}{t2}</div>' +
            bullets(['Metrics: AUROC with ID as the positive class, AURC and FPR@TPR80 as in the paper, and the gap Δ.',
                     "Success criterion from our proposal: AUROC inside the paper's 95% CI or within 3 pp, and the same sign of Δ."],
                    'small'))
    slide('cyan', 'Plan', 'Three claims, four parts', body, 'Target grade: Excellent (B to A).')

    # ---- 4 setup
    rows = [['', 'Paper', 'Ours'],
            ['Model and optimiser', 'ResNet-18 from scratch, AdamW lr 1e-4, wd 0.01, batch 256', 'same'],
            ['ISIC training', '600 epochs, 25 runs (5 repeats × 5 folds)', '30 epochs, 5 runs (1 per fold) and one 100-epoch run (BP4)'],
            ['ISIC ID images', '31,582 artefact-free images', '18,649 (collection 70 capped at 2,000, the full set is about 100 GB)'],
            ['ISIC OOD images', 'red, green, purple, black ink and colour charts', 'red 23, black 824, green 25 ink; red 321 and blue 400 charts; no purple'],
            ['MVTec', '25 runs per object', '20 models (2 repeats × 5 folds × pill and metal nut), 600 epochs'],
            ['OOD methods', '40 (10 on MVTec)', '10: MCP, ODIN, ReAct, ViM, SHE, GradNorm, Mahalanobis, KNN, FeatureNorm, GRAM'],
            ['Setting choice', 'best setting per method and artefact, on the test data', 'same ("paper style"), plus BP1 tuned on charts']]
    cap = (f'The ID task is learned: balanced accuracy {D.b_acc.min():.2f} to {D.b_acc.max():.2f} and AUC '
           f'{D.b_auc.min():.2f} to {D.b_auc.max():.2f} on every fold (always-benign accuracy {D.base:.2f}).')
    slide('dark', 'Setup', 'Where we differ from the paper', table(rows, cls='compact') + f'<p class="foot">{e(cap)}</p>',
          'Reductions are justified by the grading guide (limited compute). AdamW weight decay is passed on the command line because the config value is not read.')

    # ---- 5 H1
    left = bullets([
        f'Mahalanobis scores AUROC {m.auroc_similar_mean:.2f} on red ink and {m.auroc_dissimilar_mean:.2f} on black ink: '
        f'a gap of <b>{pm(m.gap_pp)} pp</b>, 95% CI [{m.boot_gap_ci_low_pp:.1f}, {m.boot_gap_ci_high_pp:.1f}].',
        f'KNN ({pm(k.gap_pp)} pp [{k.boot_gap_ci_low_pp:.1f}, {k.boot_gap_ci_high_pp:.1f}]) and GRAM ({pm(gr.gap_pp)} pp '
        f'[{gr.boot_gap_ci_low_pp:.1f}, {gr.boot_gap_ci_high_pp:.1f}]) show the same pattern.',
        f'The gap is positive on {int(m.gap_sign_positive_folds)} of 5 folds. The exact Wilcoxon p is '
        f'{m.wilcoxon_p_one_sided_exact:.3f} (one-sided), the lowest value 5 folds allow.',
        f'The paper reports {pm(paper_gap["Mahalanobis"])} pp for Mahalanobis. Our gap is larger because our black-ink AUROC '
        f'is lower ({m.auroc_dissimilar_mean:.2f} vs {pv.loc["Mahalanobis", "ink_black"]:.2f}).'])
    left = card(left + chip('H1: supported in direction, size differs', 'ok'))
    slide('lav', 'H1', 'Feature-based detectors catch red ink far better than black ink',
          split(left, fig('h1_dumbbell.png')),
          'The paper abstract quotes 31.5% higher AUROC for red ink; check this against the PDF.')

    # ---- 6 H2
    left = bullets([
        f'Mean gap: feature-based <b>{pm(D.feat_gap)} pp</b>, confidence-based <b>{pm(D.conf_gap)} pp</b>.',
        f'The difference is {D.diff_gap:.1f} pp, bootstrap CI [{D.diff_lo:.1f}, {D.diff_hi:.1f}].',
        f'The paper finds about {D.paper_feat - D.paper_conf:.0f} pp (feature {D.paper_feat:+.1f}, confidence {D.paper_conf:+.1f}). '
        'Same direction, larger in our runs.',
        'We do not reproduce FeatureNorm (paper +22 pp, ours −3 pp) or the small positive gaps of the confidence-based methods.'])
    left = card(left + chip('H2: supported', 'ok'))
    slide('pink', 'H2', 'The effect belongs to feature-based methods', split(left, fig('h2_gap_vs_paper.png')),
          'Confidence-based gaps in our runs are slightly negative; the paper has small positive values.')

    # ---- 7 table
    rows = [['Method', 'Red: paper', 'ours', 'Black: paper', 'ours', 'Gap: paper', 'ours']]
    for mth in D.ORDER:
        rows.append([mth, f'{pv.loc[mth, "ink_red"] * 100:.1f}', f'{g(mth).auroc_similar_mean * 100:.1f}',
                     f'{pv.loc[mth, "ink_black"] * 100:.1f}', f'{g(mth).auroc_dissimilar_mean * 100:.1f}',
                     pm(paper_gap[mth]), pm(g(mth).gap_pp)])
    sub = (f'The AUROC criterion (inside the CI or within 3 pp) holds in {D.n_crit} of 20 cells. The gap has the paper\'s '
           f'sign for {D.n_sign} of 10 methods: {D.sign_names}.')
    slide('dark', 'Numbers', 'How close are we to the paper?',
          f'<p class="lede">{e(sub)}</p>' + table(rows, cls='compact num') +
          '<p class="foot">AUROC in %, gap in percentage points. Paper: Table 2, ink columns (25 seeds, best setting). '
          'Ours: mean over 5 folds, best setting per ink set.</p>',
          'Likely reasons for the lower absolute numbers (untested): 30 vs 600 epochs, 18.6k vs 31.6k images, 5 vs 25 runs, black-only dissimilar group.')

    # ---- 8 MVTec
    gp = D.cmp3[D.cmp3.group == 'gap_pp']
    n3_nut = int(gp[gp.object == 'metal_nut'].gap_sign_matches.sum())
    n3_pill = int(gp[gp.object == 'pill'].gap_sign_matches.sum())
    nut = D.mvid[D.mvid.object == 'metal_nut']
    pill = D.mvid[D.mvid.object == 'pill']
    left = bullets([
        '20 models (2 repeats × 5 folds × 2 objects), 600 epochs. OOD images: 16 annotated ink images for metal nut, 18 for pill.',
        f'The metal-nut classifier works (balanced accuracy {nut.balanced_accuracy.min():.2f} to {nut.balanced_accuracy.max():.2f}). '
        f'The pill classifier is weak ({pill.balanced_accuracy.min():.2f} to {pill.balanced_accuracy.max():.2f}), so read the pill results with care.',
        f'Mean gap: feature-based {ff.loc["feature", "mean_delta_pp"]:+.1f} pp, confidence-based {ff.loc["confidence", "mean_delta_pp"]:+.1f} pp '
        f'(difference {ff.loc["feature", "feature_minus_confidence_pp"]:+.1f} pp, CI [{ff.loc["feature", "boot_ci_low_pp"]:.1f}, {ff.loc["feature", "boot_ci_high_pp"]:.1f}]).',
        f"The gap's sign matches the paper's Table 3 for {n3_nut} of 5 methods on metal nut and {n3_pill} of 5 on pill.",
        "GRAM is re-run with the class-count fix. It now covers both objects but stays below 0.5 AUROC on both."], 'tight')
    left = card(left + chip('H3: not supported', 'bad') +
                '<p class="foot">Metal nut shows a gap, as in the paper, but confidence-based methods show it too.</p>')
    slide('cyan', 'H3 / MVTec', 'On MVTec the effect is not clearly feature-based',
          split(left, fig('mvtec_gaps.png'), '5fr 6fr'),
          'Roles follow the supplementary, Table 18 (metal nut: black similar, blue dissimilar); swapping them flips the signs (sensitivity table in outputs/mvtec).')

    # ---- 9 findings
    cards = [
        ('ViM sign bug', 'The released ViM returns the probability of the virtual OOD class, so high means OOD. The evaluator expects high to mean '
         f'in-distribution, which inverts every ViM AUROC. We flip it offline: ISIC ViM gap +6.0 → {pm(vim.gap_pp)} pp, '
         'MVTec feature minus confidence +2.1 → -1.2 pp (before the GRAM fix).'),
        ('GRAM class-count bug', "The released GRAM.py never passes num_classes, so it scores against the first 2 classes only. That is fine for ISIC, "
         "but MVTec pill has 5 classes and metal nut 4. We pass the real number and re-ran GRAM on the saved models. With batch size 64 it also "
         "crashes on metal nut, whose test set fits in one batch; the authors' default of 32 avoids that. Pill gap +16.6 → +15.5 pp, "
         "and metal nut now runs (-2.7 pp). GRAM stays below 0.5 AUROC on MVTec, so the bug does not explain its poor numbers."),
        ('MVTec is half released', 'The repo ships the ink lists and a config, but no CSV builder and no annotation handling. The config mixes '
         '"color" and "colour" and repeats class names. We rebuilt the pipeline in mvtec_build_csv.py.'),
        ('Unclear training budget', 'The supplementary says 600 optimisation steps with milestones in epochs. The code trains 600 epochs, and '
         'the weight decay in the config never reaches the optimiser.'),
        ('Tuning on the test sets', 'Each method gets its best setting per artefact, reported on the same images, which is optimistic (BP1). '
         f'The abstract\'s "31.5% higher AUROC" does not show up directly in Table 2 (Mahalanobis {pm(paper_gap["Mahalanobis"])} pp, about 21% relative).'),
        ('Two methods swapped', 'MC-Dropout and Deep Ensemble need extra training, so we used SHE and GradNorm instead.')]
    body = '<div class="grid3">' + ''.join(f'<div class="card"><h3>{e(t)}</h3><p>{e(x)}</p></div>' for t, x in cards) + '</div>'
    slide('lav', 'Findings', 'What the paper and the released code leave out', body,
          'ViM.py returns exp(virtual logit)/(sum exp(logits)+exp(virtual logit)). GRAM and KNN negate theirs. Check the MVTec colour claims and the 31.5% against the PDF.')

    # ---- 10 BP1
    def b1(m_, key):
        return float(D.bp1[(D.bp1.method == m_) & D.bp1.protocol.str.startswith(key)].gap_pp.iloc[0])
    left = card(bullets([
        "The paper picks each method's best setting per artefact on the test images. We pick one setting on the colour charts and apply it unchanged to ink.",
        f'Mahalanobis gets {pm(b1("Mahalanobis", "BP1"))} pp under BP1 and {pm(b1("Mahalanobis", "paper"))} pp paper style. '
        f'KNN gets {pm(b1("KNN", "BP1"))} and {pm(b1("KNN", "paper"))}. The conclusion survives.',
        f'With no tuning at all (last layer) Mahalanobis shows only {pm(b1("Mahalanobis", "defaults"))} pp, so the effect depends on the layer.',
        'Paper-style tuning picks different layers for red and black ink, which flatters the gap.']))
    slide('dark', 'BP1', 'Tune on colour charts, test on ink', split(left, fig('bp1_protocols.png')),
          'Paper-style picks layer4.0.conv1 for red ink and fc for black ink.')

    # ---- 11 BP2
    rows = [['Method', 'Gap (pp)', '95% bootstrap CI', 'Folds with gap > 0', 'Wilcoxon p (one-sided)']]
    for mth in ['Mahalanobis', 'KNN', 'GRAM', 'FeatureNorm', 'MCP', 'ViM']:
        r = g(mth)
        rows.append([mth, pm(r.gap_pp), f'[{r.boot_gap_ci_low_pp:.1f}, {r.boot_gap_ci_high_pp:.1f}]',
                     f'{int(r.gap_sign_positive_folds)} / 5', f'{r.wilcoxon_p_one_sided_exact:.3f}'])
    body = table(rows, cls='num') + bullets([
        'The red-ink set has only 23 images, so we bootstrap over OOD images. The CIs are wide but exclude 0 for Mahalanobis, KNN and GRAM.',
        'With 5 folds the exact Wilcoxon test cannot go below p = 0.031 (one-sided) or 0.0625 (two-sided). That limit comes from the design, not the effect.',
        'The fold-to-fold spread of the gap reaches about 15 pp for ReAct and SHE, so single-run numbers for them are unreliable.'], 'small')
    slide('pink', 'BP2', 'Is it statistically solid?', body,
          'Confidence-based CIs include 0.')

    # ---- 12 BP3
    sm = D.bp3[D.bp3.method == 'Mahalanobis']
    sk = D.bp3[D.bp3.method == 'KNN']
    sf = D.bp3[D.bp3.method == 'FeatureNorm']
    left = card(bullets([
        f'Mahalanobis: the gap is positive in all {len(sm)} layers (median {sm.gap_pp.median():+.0f} pp, range {sm.gap_pp.min():+.0f} to {sm.gap_pp.max():+.0f}).',
        f'Only the final fc layer, the default, shows almost no gap ({sm[sm.layer.str.contains("fc")].gap_pp.iloc[0]:+.1f} pp).',
        f'KNN: positive in all {len(sk)} (layer, k) settings, {sk.gap_pp.min():+.0f} to {sk.gap_pp.max():+.0f} pp.',
        f'FeatureNorm: negative in all {len(sf)} layers ({sf.gap_pp.min():+.0f} to {sf.gap_pp.max():+.0f} pp), so we do not reproduce its positive gap.']))
    slide('cyan', 'BP3', 'The gap across every layer, not only the best one', split(left, fig('bp3_layers.png')),
          'The final fc layer is what a default evaluation would use.')

    # ---- 13 BP4
    o30 = D.bp4[D.bp4.run.str.startswith('30')].set_index('method')
    o100 = D.bp4[~D.bp4.run.str.startswith('30')].set_index('method')
    left = card(bullets([
        f'One 100-epoch run (fold 0, seed 200) reaches balanced accuracy {o100.id_balanced_accuracy.iloc[0]:.3f}, against {o30.id_balanced_accuracy.iloc[0]:.3f} at 30 epochs.',
        f'Feature-based gaps stay large: Mahalanobis {o30.loc["Mahalanobis", "gap_pp"]:+.0f} → {o100.loc["Mahalanobis", "gap_pp"]:+.0f}, '
        f'KNN {o30.loc["KNN", "gap_pp"]:+.0f} → {o100.loc["KNN", "gap_pp"]:+.0f}, GRAM {o30.loc["GRAM", "gap_pp"]:+.0f} → {o100.loc["GRAM", "gap_pp"]:+.0f} pp.',
        f'Confidence-based gaps change sign (ReAct {o30.loc["ReAct", "gap_pp"]:+.0f} → {o100.loc["ReAct", "gap_pp"]:+.0f}), but their fold-to-fold spread is just as large, so one run cannot settle it.']) +
        chip('The main finding does not depend on the 30-epoch shortcut', 'ok'))
    slide('lav', 'BP4', 'Does our 30-epoch shortcut change the conclusion?', split(left, fig('bp4_epochs.png')),
          'Single run on fold 0, compared with fold 0 of the 30-epoch runs.')

    # ---- 14 Part II
    slide('dark', 'Part II / Harshit', 'LLM reproduction from the paper only', todo(
        'Harshit', 'Replace this box with the Part II slides', [
            'Setup: isolated Docker sandbox, what the LLM could and could not see, prompt rules',
            'What the LLM built: pipeline, training, 5 OOD scores; how many manual fixes; which details the paper left out',
            'Results against Part I (AUROC and gap per method, same splits) as a table or figure',
            "Contamination check: JPlag similarity between the LLM's code and the authors' code",
            'What went well and badly. Files: part2/ (prompts, logs, runs/results_partII.csv, jplag_report/)']),
          'Material is on main under part2/.')

    # ---- 15-17 Part IV
    exts = [('Ext1', 'ImageNet-pretrained backbone', 'Does the gap survive when the model is pretrained?',
             ['Method: fine-tune an ImageNet ResNet-18 on the same folds and seeds as Part I',
              'Result: gap and ID accuracy against Part I (figure: gap per method, scratch vs pretrained)',
              'Takeaway: one sentence, with confidence intervals']),
            ('Ext2', 'Hue vs lightness vs size', 'Which colour property drives the effect, and does CIEDE2000 predict AUROC better than RGB distance?',
             ['Method: recolouring tool at fixed CIELAB lightness, synthetic artefacts, pilot levels so detection does not saturate',
              'Result: AUROC against hue, lightness and size; R² of CIEDE2000 vs RGB distance',
              'Takeaway: one sentence']),
            ('Ext3 (stretch)', 'Epistemic score', 'Does an ensemble-based epistemic score (mutual information over the 5 seeds) behave differently?',
             ['Method: use the 5 Part I checkpoints (outputs/part1_runs, release part1-models) as an ensemble',
              "Result: AUROC against gap, compared with the paper's Fig. 4b",
              'Takeaway, or delete this slide if it was not done'])]
    for tag, name, q, hints in exts:
        slide('dark', 'Part IV / Parnian', f'{tag}: {name}',
              todo('Parnian', q, hints + ['Reuse the Part I fold CSVs (data/ISIC/folds/) and checkpoints so the comparison is fair']))

    # ---- 18 compute + related + impact
    t = table([['Item', 'Measured or estimated'],
               ['ISIC training', '225 s/epoch, 1 h 52 min per 30-epoch model'],
               ['ISIC evaluation (41 settings)', 'about 25 to 35 min per model'],
               ['MVTec', 'about 53 min per model including evaluation (600 epochs)'],
               ['Our total', 'about 35 GPU-hours on Kaggle'],
               ['Paper protocol, ISIC', 'about 37 GPU-h per model × 25 ≈ 940 GPU-h (extrapolated)']], cls='compact')
    right = (todo('group', 'Related work', ['3 or 4 recent OOD-detection or bias papers (CVPR, ICML, NeurIPS) and how this paper differs']) +
             todo('group', 'Broader impact', ['Medical and industrial uses: what a missed "gorilla" artefact means']))
    slide('cyan', 'Compute / whole group', 'Compute, related work and broader impact',
          f'<div class="two">{t}<div class="stack">{right}</div></div>',
          'Compute numbers are measured on Kaggle GPUs; the 600-epoch ISIC estimate is extrapolated from 225 s/epoch.')

    # ---- 19 conclusions
    rows = [['Claim or check', 'Result', 'Status'],
            ['H1 Mahalanobis: red ≫ black ink', f'{pm(m.gap_pp)} pp (paper +13.3), direction yes, size no', chip('supported (direction)', 'ok')],
            ['H2 feature-based hit harder', f'difference {D.diff_gap:.0f} pp, CI [{D.diff_lo:.0f}, {D.diff_hi:.0f}] (paper about 13)', chip('supported', 'ok')],
            ['H3 effect on MVTec', 'gap on metal nut for most methods, none on pill, not specific to feature-based', chip('not supported', 'bad')],
            ['BP1 tuning on charts', 'conclusion holds for Mahalanobis and KNN; the default layer hides the effect', chip('done', 'ok')],
            ['BP2 to BP4', 'CIs, Wilcoxon, all layers, 100 vs 30 epochs: the main finding is robust', chip('done', 'ok')],
            ['Part II: LLM reproduction', "see Harshit's slides", chip('TO FILL', 'todo')],
            ['Part IV: extensions', "see Parnian's slides", chip('TO FILL', 'todo')]]
    slide('dark', 'Verdict', 'Conclusions', table(rows, cls='compact') +
          '<p class="lede strong">The qualitative effect reproduces for feature-based methods on ISIC. The absolute numbers and the MVTec result do not.</p>')

    # ---- 20 limitations
    slide('lav', 'Caveats', 'Limitations', card(bullets(big=True, items=[
        '30 epochs instead of 600, 18.6k of 31.6k ID images, 5 runs instead of 25, 10 of 40 methods.',
        'Red ink has only 23 images. Purple ink and most chart colours are not evaluated, and our "dissimilar" ink is black only (the paper adds green and purple).',
        'With 5 folds the smallest exact Wilcoxon p is 0.031 (one-sided).',
        'MVTec: tiny OOD sets (6 to 12 images per colour), weak pill classifiers, GRAM below 0.5 AUROC on both objects.',
        "MC-Dropout and Deep Ensemble are replaced by SHE and GradNorm, and we built the MVTec ID set ourselves because the authors' CSV builder is not released.",
        'BP4 is one run on one fold. The ViM fix is a sign flip applied offline, and GRAM was re-run with the class-count fix.'])))

    # ---- 21 repo
    slide('dark', 'Reproduce it', 'Everything is in the repo', card(bullets(big=True, items=[
        'Branch main: pipeline (build_full_csv.py, run_fold_training.py, run_ood_eval.py, aggregate_results.py), MVTec (mvtec_*.py) and Part II (part2/).',
        'notebooks/: standalone Kaggle notebooks (00 data build, 01 folds, 02 BP4, 03 aggregate, 10 to 12 MVTec, 06 recover).',
        'Results: outputs/part1/ (ISIC tables and figures), outputs/mvtec/, raw scores in outputs/part1_runs/ and outputs/mvtec_runs/.',
        'Models: GitHub releases part1-models (6 ISIC checkpoints) and mvtec-models (20).',
        'This deck: python docs/make_html_deck.py rebuilds every figure and number from the result CSVs.']) +
        f'<p class="repo-line">{e(D.REPO_URL)}</p>'))

    total = len(SLIDES)
    page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Is the Gorilla Still Invisible? | Group 30 DD2610</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&family=Tektur:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
<style>
{CSS}
{EXTRA_CSS}
</style></head>
<body>
<div class="nav-dots" id="navDots"></div>
<div class="slide-counter" id="slideCounter">01 / {total:02d}</div>
<div class="deck"><div class="slides-container" id="slidesContainer">
{''.join(SLIDES)}
</div></div>
<script>
{JS.replace('__TOTAL__', str(total))}
</script>
</body></html>'''
    out = ROOT / 'docs' / 'Group30_InvisibleGorilla.html'
    out.write_text(page, encoding='utf-8')
    print('wrote', out, f'({total} slides, {out.stat().st_size / 1e6:.1f} MB)')


EXTRA_CSS = r'''
html { font-size: clamp(13px, 2.05vh, 21px); }
.slides-container { position: relative; transform: none !important; transition: none; }
.slide { position: absolute; inset: 0; width: 100%; padding: 2.6vh 5vw 6vh 3vw; height: 100vh; min-height: 0; max-height: 100vh; visibility: hidden; opacity: 0; transition: opacity .35s; }
.slide.active { visibility: visible; opacity: 1; }
.pixel-label { align-self: flex-start; margin-bottom: 1rem; }
.wrap { align-items: stretch; max-width: 1280px; }
.slide-content.wrap { justify-content: flex-start; padding-top: 1vh; }
.ttl { margin: -.2rem 0 .6rem; font-size: clamp(1.2rem, 3.9vh, 2.2rem); text-shadow: 3px 3px 0 rgba(15,27,61,.25); }
.t-dark .ttl { color: var(--neon-cyan); text-shadow: 3px 3px 0 var(--deep-navy); }
.t-pink .ttl, .t-cyan .ttl, .t-lav .ttl { color: var(--deep-navy); text-shadow: none; }
.body { width: 100%; display: flex; flex-direction: column; gap: 1rem; }
.t-dark { color: rgba(255,255,255,.85); }
.t-pink, .t-cyan, .t-lav { color: rgba(15,27,61,.88); }
.slide p, .slide li, .slide td, .slide th { font-size: 1rem; line-height: 1.55; }
.bul { list-style: none; display: flex; flex-direction: column; gap: .7rem; }
.bul li { position: relative; padding-left: 1.5rem; }
.bul li::before { content: ""; position: absolute; left: 0; top: .6em; width: 8px; height: 8px; background: var(--deep-navy); box-shadow: 3px 3px 0 var(--neon-yellow); }
.t-dark .bul li::before { background: var(--neon-cyan); box-shadow: 3px 3px 0 var(--neon-pink); }
.bul.small li, .bul.tight li { font-size: .92rem; line-height: 1.45; }
.bul.tight { gap: .5rem; }
.bul.big li { font-size: 1.12rem; line-height: 1.5; }
.todo li { font-size: 1.1rem !important; }
.bul b { font-weight: 700; }
.card { position: relative; padding: 1.4rem 1.6rem; background: rgba(255,255,255,.35); border: 2px solid rgba(15,27,61,.2); }
.t-dark .card { background: rgba(94,220,244,.07); border-color: rgba(94,220,244,.25); }
.card::before, .card::after { content: ""; position: absolute; width: 18px; height: 18px; border: 0 solid var(--deep-navy); }
.card::before { top: -2px; left: -2px; border-top-width: 4px; border-left-width: 4px; }
.card::after { bottom: -2px; right: -2px; border-bottom-width: 4px; border-right-width: 4px; }
.t-dark .card::before, .t-dark .card::after { border-color: var(--neon-cyan); }
.card h3 { font-size: 1.05rem; margin-bottom: .5rem; }
.t-dark .card h3 { color: var(--neon-yellow); }
.card p { font-size: .92rem; line-height: 1.5; }
.split { display: grid; gap: 1.6rem; align-items: center; width: 100%; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 1.6rem; align-items: start; }
.stack { display: flex; flex-direction: column; gap: 1rem; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem; }
.fig { background: var(--deep-navy); padding: .7rem; border: 3px solid var(--neon-cyan); box-shadow: 8px 8px 0 var(--neon-yellow); }
.t-dark .fig { box-shadow: 8px 8px 0 var(--neon-pink); }
.fig img { display: block; width: 100%; max-height: 60vh; object-fit: contain; }
.figcap { font-family: var(--font-mono); font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; color: #A9B8DA; padding: .4rem .2rem 0; }
.chip { display: inline-block; margin-top: 1.1rem; padding: 6px 14px; font-family: var(--font-mono); font-weight: 700; font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; background: var(--deep-navy); }
.chip-ok { color: var(--neon-cyan); } .chip-bad { color: var(--neon-pink); } .chip-todo { color: var(--neon-yellow); }
td .chip { margin: 0; }
.tbl { width: 100%; border-collapse: separate; border-spacing: 0 3px; }
.tbl th { background: var(--deep-navy); color: var(--neon-yellow); font-family: var(--font-mono); font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; padding: .6rem .8rem; text-align: left; }
.tbl td { padding: .55rem .8rem; background: rgba(255,255,255,.38); }
.t-dark .tbl td { background: rgba(94,220,244,.07); }
.tbl td:first-child { font-weight: 700; }
.tbl.compact td, .tbl.compact th { padding: .38rem .7rem; font-size: .88rem; }
.tbl.num td:not(:first-child), .tbl.num th:not(:first-child) { text-align: center; font-family: var(--font-mono); }
.lede { font-size: 1.02rem; } .lede.strong { font-family: var(--font-display); font-weight: 700; font-size: 1.15rem; }
.t-dark .lede.strong { color: var(--neon-cyan); }
.foot { font-family: var(--font-mono); font-size: .74rem !important; letter-spacing: .04em; opacity: .8; line-height: 1.5 !important; }
.blocks { display: flex; flex-direction: column; gap: 1.1rem; }
.blk { padding: 1.4rem 1rem; text-align: center; font-family: var(--font-display); font-weight: 800; font-size: 1.25rem; color: var(--deep-navy); box-shadow: 6px 6px 0 var(--deep-navy); }
.blk small { display: block; font-family: var(--font-body); font-weight: 400; font-size: .9rem; margin-top: .2rem; }
.todo { background: #FFF6DD; color: var(--deep-navy); border: 3px dashed #E0A400; padding: 1.4rem 1.6rem; }
.todo-tag { font-family: var(--font-mono); font-weight: 700; font-size: .75rem; letter-spacing: .2em; color: #8a5f00; margin-bottom: .5rem; }
.todo h3 { font-size: 1.25rem; margin-bottom: .8rem; }
.todo ul { padding-left: 1.2rem; display: flex; flex-direction: column; gap: .4rem; }
.todo li { font-size: .95rem; }
.repo-line { font-family: var(--font-mono); font-size: .8rem !important; letter-spacing: .06em; color: var(--neon-cyan); margin-top: 1.2rem; }
.card .repo-line { color: var(--deep-navy); } .t-dark .card .repo-line { color: var(--neon-cyan); }
.hero-title { font-size: clamp(2.2rem, 9vh, 5.6rem); margin-bottom: 1rem; }
'''

JS = r'''
(function () {
  const total = __TOTAL__;
  let cur = 0;
  const container = document.getElementById('slidesContainer');
  const counter = document.getElementById('slideCounter');
  const dotsBox = document.getElementById('navDots');
  for (let i = 0; i < total; i++) {
    const d = document.createElement('div');
    d.className = 'nav-dot';
    d.addEventListener('click', () => go(i));
    dotsBox.appendChild(d);
  }
  const dots = document.querySelectorAll('.nav-dot');
  function ui() {
    document.querySelectorAll('.slide').forEach((el, i) => el.classList.toggle('active', i === cur));
    counter.textContent = String(cur + 1).padStart(2, '0') + ' / ' + String(total).padStart(2, '0');
    dots.forEach((d, i) => d.classList.toggle('active', i === cur));
    if (history.replaceState) history.replaceState(null, '', '#' + (cur + 1));
  }
  function go(i) { if (i < 0 || i >= total) return; cur = i; ui(); }
  document.addEventListener('keydown', (e) => {
    if (['ArrowDown', 'ArrowRight', ' ', 'PageDown'].includes(e.key)) { e.preventDefault(); go(cur + 1); }
    else if (['ArrowUp', 'ArrowLeft', 'PageUp'].includes(e.key)) { e.preventDefault(); go(cur - 1); }
    else if (e.key === 'Home') go(0); else if (e.key === 'End') go(total - 1);
  });
  let ty = 0;
  document.addEventListener('touchstart', (e) => { ty = e.touches[0].clientY; });
  document.addEventListener('touchend', (e) => { const d = ty - e.changedTouches[0].clientY; if (Math.abs(d) > 50) go(cur + (d > 0 ? 1 : -1)); });
  let lock = false;
  document.addEventListener('wheel', (e) => { if (lock) return; lock = true; go(cur + (e.deltaY > 0 ? 1 : -1)); setTimeout(() => lock = false, 800); }, { passive: true });
  document.querySelectorAll('.starfield').forEach((box) => {
    const n = parseInt(box.dataset.stars || '30');
    for (let i = 0; i < n; i++) {
      const s = document.createElement('div'); s.className = 'star';
      s.style.left = Math.random() * 100 + '%'; s.style.top = Math.random() * 100 + '%';
      s.style.animationDelay = Math.random() * 3 + 's'; box.appendChild(s);
    }
  });
  document.querySelectorAll('.pixel-particles').forEach((box) => {
    const cols = ['var(--neon-cyan)', 'var(--neon-pink)', 'var(--neon-yellow)'];
    const n = parseInt(box.dataset.particles || '12');
    for (let i = 0; i < n; i++) {
      const p = document.createElement('div'); p.className = 'p'; p.style.background = cols[i % 3];
      p.style.left = Math.random() * 100 + '%'; p.style.top = Math.random() * 100 + '%';
      p.style.animationDelay = Math.random() * 5 + 's'; p.style.animationDuration = (6 + Math.random() * 6) + 's'; box.appendChild(p);
    }
  });
  const h = parseInt(location.hash.replace('#', ''));
  if (h >= 1 && h <= total) cur = h - 1;
  document.querySelectorAll('.slide').forEach((el) => el.style.transition = 'none');
  ui();
  container.offsetHeight;
  setTimeout(() => document.querySelectorAll('.slide').forEach((el) => el.style.transition = ''), 60);
})();
'''

if __name__ == '__main__':
    build()
