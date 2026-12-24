# Part I (reproduction) and Part III (best-practice checks): results text

Draft for the presentation and README. All numbers come from `outputs/part1/` (aggregated from 5 folds of
ResNet-18 + one 100-epoch run). Gap = AUROC(similar) - AUROC(dissimilar) in percentage points (pp); red ink is
"similar" to the lesion, black ink "dissimilar". Paper numbers: Table 2 of the CVPR 2026 paper (same numbers in arXiv 2602.20068v1), ink columns
(`paper_table2.csv`).

## 1. What we ran (and how it differs from the paper)

| | Paper | Ours |
|---|---|---|
| Model | ResNet-18, trained from scratch | same |
| Optimiser | AdamW, lr 1e-4, wd 0.01, batch 256 | same |
| Training | 600 (epochs/steps, the source is ambiguous) | **30 epochs** (225 s/epoch on Kaggle GPUs) |
| ID images | 31,582 artefact-free | **18,649** (collection 70 capped at 2000 images; the whole collection is about 100 GB) |
| Runs | 25 (5 repeats x 5 folds) | **5 folds, 1 seed each** (plus one 100-epoch run for BP4) |
| OOD sets | red, green, purple, black ink; colour charts | red 23, black 824, green 25 images; chart_red 321, chart_blue 400 |
| Methods | 40 | 10: MCP, ODIN, ReAct, ViM, SHE, GradNorm, Mahalanobis, KNN, FeatureNorm, GRAM |
| Setting choice | best per method and artefact type | same ("paper-style"), plus our BP1 alternative |
| Splits | authors' 5-fold splits (train / validation / test) | own 5-fold split of the 18,649 images; the validation part is the ID test set (no early stopping, last-epoch model) |

The ID task is learned: balanced accuracy 0.76-0.78 and AUC 0.84-0.86 on every fold (always-benign baseline:
accuracy 0.72). The reductions above are justified under the grading guide's allowance for smaller experiments.

## 2. Part I: comparison with the paper (ink, best setting)

Success criterion from the proposal: AUROC within the paper's 95% CI or within 3 points, and the gap has the same sign.

- **Absolute AUROC: criterion met in 2 of 20 cells** (Mahalanobis on red ink, 0.765 vs 0.770; ReAct on black ink).
  Our AUROCs are mostly lower than the paper's, most clearly on black ink (Mahalanobis 0.44 vs 0.64, KNN 0.48 vs 0.70).
- **Gap sign matches in 4 of 10 methods** (SHE, Mahalanobis, KNN, GRAM). It does not match for MCP, ODIN, ReAct, ViM,
  GradNorm and FeatureNorm (the paper has FeatureNorm at +22.2 pp, we have -3.4 pp).
- **Direction of the main effect is reproduced.** Feature-based methods have a large positive gap, confidence-based
  methods have a gap near zero or negative.

| Method | Paper gap (pp) | Our gap (pp) |
|---|---|---|
| Mahalanobis | +13.3 | +32.1 |
| KNN | +15.6 | +33.4 |
| GRAM | +7.6 | +13.3 |
| FeatureNorm | +22.2 | -3.4 |
| MCP / ODIN / SHE / GradNorm | +1.1 / +0.4 / -0.2 / +3.2 | -8.9 / -5.6 / -4.3 / -6.6 |
| ViM (sign-corrected, see below) | +0.8 | -6.5 |

### Verdicts
- **H1 (Mahalanobis detects red ink better than black): supported in direction, not in size.** Gap +32.1 pp,
  positive on 5 of 5 folds, bootstrap 95% CI [24.1, 39.3], exact Wilcoxon p = 0.031 (the smallest possible with 5
  folds). The paper's gap is +13.3 pp; ours is larger because our black-ink AUROC is much lower. As a relative
  change ours is +72% (0.765 vs 0.444) and the paper's Table 2 gives +21% (0.770 vs 0.636), so neither reading
  matches the abstract's "31.5% higher"; the paper does not say which numbers that figure uses.
- **H2 (feature-based methods drop more than confidence-based): supported.** Mean gap feature-based +18.9 pp,
  confidence-based -6.0 pp; difference 24.8 pp, bootstrap CI [10.0, 38.7]. On the same 10 methods the paper's ink
  columns give a difference of about 13 pp. The proposal quotes the paper's headline 7.1 vs 1.5 pp, which averages
  ink and colour charts over all its methods; we compare on ink only because our chart groups (red vs blue) are
  our own choice.
- **H3 (MVTec): not supported.** Family mean gap feature-based +5.3 pp vs confidence-based +9.0 pp (difference -3.7 pp,
  CI [-11.9, 4.3]), with GRAM fixed and now included for both objects (see below; as released: +7.8 vs +9.0,
  difference -1.2 pp, CI [-9.4, 7.0]). Gap sign matches the paper's Table 3 in 5/5 methods on metal nut and 1/5 on
  pill; pill classifiers are weak (balanced accuracy 0.29-0.47; accuracy no better than always predicting "good").
  Details in outputs/mvtec/mvtec_summary.md (as released: outputs/mvtec_as_released/).

### AURC and FPR@TPR80
The proposal also lists AURC and FPR@TPR80. They come from the same runs and settings as the AUROC table (mean over
the 5 folds in `outputs/part1/aurc_fpr_summary.csv`). FPR@TPR80 tells the same story as AUROC: KNN and Mahalanobis
let through far fewer red-ink images than black ones (0.39 vs 0.73 and 0.40 vs 0.82), while the confidence-based
methods do a bit worse on red (e.g. MCP 0.75 vs 0.60). AURC can't be compared between the two colours, because it
depends on how many OOD images are mixed into the test set (23 red vs 824 black), so we only use it to compare
methods on the same colour.

### Robustness checks
Two things in the data could make the ink gap look bigger than it is, so we recomputed it from the saved scores with
the same settings (`extra_checks.py`, results in `outputs/part1/extra_checks.csv`).
- Red-ink collection: 12 of the 23 red-ink images come from one small collection that has only 3 clean images in
  training, so part of the gap could be "unfamiliar collection" rather than ink colour. With only the 11 red images
  from other collections, Mahalanobis goes from +32.1 to +20.3 pp and KNN from +33.4 to +20.5 pp, both still
  positive on 5/5 folds. Family means become +10.0 (feature) vs -12.9 pp (confidence). So H1 and H2 keep their
  direction, but the collection explains part of the size. With 11 images this is only a rough check.
- Duplicate images: the authors' training list has some ISIC images under two folders, so 44-62 ID test images per
  fold are also in training. Dropping them changes every gap by 0.5 pp or less.

### ViM sign correction
The released ViM (source/post_hoc_methods/ViM.py) returns the probability of the virtual OOD class (high = OOD) without
negating it, unlike GRAM and KNN. Raw ViM AUROCs were therefore inverted. We flip it offline
(ige_lib.FLIP_SCORE_METHODS, `--keep-raw-sign` to disable). All ViM numbers here are corrected.

### GRAM class count
In the released source/post_hoc_methods/GRAM.py, `evaluate` calls `calculate_total_deviations` without
`num_classes`, so the default of 2 is used and every class after the first two is ignored. This has no effect on
ISIC (2 classes), but MVTec pill has 5 classes and metal nut 4. We pass the real number of classes and re-run only
GRAM on the saved MVTec models (notebook 13, `mvtec_gram_merge.py`); the original numbers are kept as "as released".
The metal-nut crash comes from the batch size: with our default of 64, metal nut's ID test set (62-63 images) fits
in one batch, and then `calculate_total_deviations` returns a torch tensor instead of a numpy array, which
`ood_evaluation` misreads ("too many values to unpack"). With the authors' default batch size of 32 it takes two
batches and works, so the GRAM re-run uses 32. GRAM scores do not depend on the batch size, and ISIC is not affected.
The paper reports normal GRAM results for both MVTec objects (supplementary Table 18), so the authors may have used
a different version of the code.

Effect of the fix (outputs/mvtec vs outputs/mvtec_as_released): pill GRAM AUROC 0.402 / 0.236 (similar / dissimilar)
becomes 0.390 / 0.235, gap +16.6 -> +15.5 pp, so the class count changes little here. Metal nut now has GRAM results:
0.351 / 0.378, gap -2.7 pp (CI [-32.0, 28.2]). GRAM stays below 0.5 on both objects, so its poor MVTec numbers are not
caused by the class-count bug. All other methods' AUROCs and gaps are unchanged; their bootstrap CIs move by up to
2.5 pp because the bootstrap draws one random stream for all methods and GRAM metal nut is now part of it.

We also checked the other MVTec methods for the same problem. KNN has the same default of 2 classes, but the real
number does reach it, so it is fine. SHE and Mahalanobis don't rely on a fixed class count, so GRAM was the only
method affected.

### Likely reasons for the differences (not tested)
Our models are weaker (30 vs 600 epochs, fewer images); our dissimilar group is black ink only, while the paper's
also includes green and purple ink; the paper averages 25 seeds and we use 5 folds; the red-ink set has only 23
images; and the paper's best-setting selection on the test sets may be optimistic.

## 3. Part III: best-practice checks

### BP1 - tune on colour charts, test on ink
Choosing the setting on the colour charts only (never on ink) and applying it unchanged to ink:

| Method | Paper-style (tuned on ink) | BP1 (tuned on charts) | Defaults |
|---|---|---|---|
| Mahalanobis | +32.1 | +36.6 | +1.4 |
| KNN | +33.4 | +30.4 | +5.1 |
| FeatureNorm | -3.4 | -11.5 | -5.6 |
| ODIN | -5.6 | -8.9 | -8.9 |

The conclusion survives for Mahalanobis and KNN. Two warnings: (i) the paper-style choice differs between the two
OOD sets (Mahalanobis uses layer4.0.conv1 for red ink and the final fc layer for black), which flatters the
test-set tuning; (ii) with default settings (last layer) the Mahalanobis gap vanishes (+1.4 pp), so the effect
depends on which layer is used.

### BP2 - uncertainty
The red-ink set has only 23 images, so we report bootstrap CIs over OOD images and an exact Wilcoxon test over
folds (`gap_summary.csv`). Mahalanobis, KNN and GRAM have a positive gap on 5 of 5 folds (p = 0.031 one-sided, the
minimum possible with 5 folds; the two-sided minimum is 0.0625) with bootstrap CIs that exclude zero. For the
confidence-based methods the CIs include zero. The fold-to-fold standard deviation of the gap is up to 15 pp for
ReAct and SHE, so single-run numbers for those methods are unreliable.

### BP3 - the gap over every setting (not just the best)
Across all 67 Mahalanobis layers the gap is positive in every one (range +1.4 to +42.2 pp, median +38.2); only the
final fc layer, the one the default uses, gives almost no gap. For KNN (201 layer/k settings) the gap is positive
in all of them (+4.0 to +40.6 pp, median +33.5). For FeatureNorm (67 layers) the gap is negative in all (-29.0 to
-3.4 pp), so FeatureNorm does not reproduce the paper's positive gap in our setup. See `bp3_gap_by_layer.png`.

### BP4 - one longer run vs 30 epochs
A 100-epoch run (seed 200, fold 0) reaches balanced accuracy 0.785 against 0.763 at 30 epochs. Feature-based gaps
stay large (Mahalanobis +32.7 to +29.9, KNN +35.6 to +31.7, GRAM +28.3 to +22.9), so the main conclusion does
not depend on the 30-epoch shortcut. Confidence-based gaps change sign (for example ReAct +21.8 to -17.0), but their
fold-to-fold spread is as large, so one extra run cannot show whether the longer training matters for them.

## 4. Limitations to state

- 30 epochs instead of 600, 18.6k of 31.6k ID images, 5 runs instead of 25, 10 of 40 methods.
- Red ink has 23 images; chart groups come from SONIC and have a placeholder label.
- With 5 folds the smallest exact Wilcoxon p is 0.031 (one-sided) / 0.0625 (two-sided).
- MC-Dropout and Deep Ensemble from the proposal were replaced by SHE and GradNorm (they need extra training).
- The paper's bracketed values in Table 2 are read as CI half-widths; their definition is not given in the text.
- BP4 is a single run on fold 0, compared with fold 0 of the 30-epoch run.
- Dissimilar ink is black only (the paper pools green, purple and black); purple ink and most chart colours are not
  evaluated.
