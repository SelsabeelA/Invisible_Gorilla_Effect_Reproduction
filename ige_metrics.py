"""ige_metrics.py -- numpy-only OOD metrics shared by run_ood_eval.py and aggregate_results.py.

Orientation everywhere: a HIGHER score means "more in-distribution" (the repo's convention);
ID images are the positive class of AUROC, exactly as in source.util.evaluate_network_utils.

FPR@TPR80 convention (fixed once, documented in the README): an image is flagged OOD when its
score is <= t. TPR(t) = fraction of OOD images flagged, FPR(t) = fraction of ID images flagged.
t is the smallest OOD-score threshold with TPR(t) >= 0.80, i.e. the ceil(0.8*n_ood)-th smallest
OOD score; the function returns FPR at that t.

AURC: risk-coverage area exactly as in outputs/experiment_outputs/analyse_outputs.py
(calculate_aurc): residual = ID-task misclassification, images are removed from lowest
confidence upward, trapezoid over the distinct confidence steps.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def clean_scores(x) -> np.ndarray:
    """float64 copy with NaN / +-inf replaced by finite extremes so ranks stay defined."""
    a = np.asarray(x, dtype=np.float64).copy()
    finite = np.isfinite(a)
    if finite.all():
        return a
    if not finite.any():
        return np.zeros_like(a)
    lo, hi = a[finite].min(), a[finite].max()
    span = max(hi - lo, 1.0)
    a[np.isnan(a)] = lo - span
    a[np.isneginf(a)] = lo - span
    a[np.isposinf(a)] = hi + span
    return a


def _average_ranks(a: np.ndarray) -> np.ndarray:
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    return ((start + cum + 1) / 2.0)[inv]


def auroc(pos_scores, neg_scores) -> float:
    """P(pos > neg) + 0.5 P(tie). pos = ID images for OOD detection."""
    pos, neg = clean_scores(pos_scores), clean_scores(neg_scores)
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = _average_ranks(np.concatenate([pos, neg]))
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fpr_at_tpr(id_scores, ood_scores, tpr: float = 0.80) -> float:
    idc, oodc = clean_scores(id_scores), clean_scores(ood_scores)
    if len(idc) == 0 or len(oodc) == 0:
        return float('nan')
    k = max(int(math.ceil(tpr * len(oodc))), 1)
    t = np.sort(oodc)[k - 1]
    return float(np.mean(idc <= t))


def aurc(correct, confidence) -> float:
    """Vectorised port of analyse_outputs.Visualise_outputs.calculate_aurc (no plotting)."""
    res = 1 - np.asarray(correct).astype(np.int64)
    conf = clean_scores(confidence)
    n = len(res)
    if n < 3:
        return float('nan')
    order = np.argsort(conf)  # same default sort as the authors' np.argsort
    res_s, conf_s = res[order], conf[order]
    err_after = res_s.sum() - np.cumsum(res_s)          # error_sum after removing i+1 images
    idx = np.arange(n - 1)                               # loop runs i = 0 .. n-2
    sel_risk = err_after[:n - 1] / (n - 1 - idx)
    change = np.ones(n - 1, dtype=bool)
    change[1:] = conf_s[1:n - 1] != conf_s[:n - 2]
    rec = np.flatnonzero(change)
    weights = np.diff(np.concatenate([[-1], rec])) / n
    risks = [res_s.sum() / n] + list(sel_risk[rec])
    tail = (n - 2) - rec[-1]
    if tail > 0:
        weights = np.append(weights, tail / n)
        risks.append(risks[-1])
    risks = np.asarray(risks)
    return float(np.sum((risks[:len(weights) - 1] + risks[1:len(weights)]) * 0.5 * weights[:len(weights) - 1]))


def aurc_reference(correct, confidence) -> float:
    """Line-by-line port of the authors' loop; used only to test aurc()."""
    residuals = 1 - np.asarray(correct).astype(np.int64)
    confidence = np.asarray(confidence, dtype=np.float64)
    n = len(residuals)
    idx_sorted = np.argsort(confidence)
    coverages, risks, weights = [], [], []
    cov = n
    error_sum = sum(residuals[idx_sorted])
    coverages.append(cov / n)
    risks.append(error_sum / n)
    tmp_weight = 0
    for i in range(n - 1):
        cov -= 1
        error_sum -= residuals[idx_sorted[i]]
        selective_risk = error_sum / (n - 1 - i)
        tmp_weight += 1
        if i == 0 or confidence[idx_sorted[i]] != confidence[idx_sorted[i - 1]]:
            coverages.append(cov / n)
            risks.append(selective_risk)
            weights.append(tmp_weight / n)
            tmp_weight = 0
    if tmp_weight > 0:
        coverages.append(0)
        risks.append(risks[-1])
        weights.append(tmp_weight / n)
    return sum((risks[i] + risks[i + 1]) * 0.5 * weights[i] for i in range(len(weights) - 1))


def wilcoxon_signed_rank_exact(diffs):
    """Exact Wilcoxon signed-rank test on paired differences (zeros dropped, ties get average ranks).

    Returns dict(n, w_plus, p_greater, p_two_sided, p_min_two_sided). With n pairs the smallest
    attainable two-sided p is 2/2**n, so n=5 folds can never reach p<0.05 two-sided
    (p_min_two_sided=0.0625); the one-sided p_greater can (min 1/2**n = 0.031).
    """
    d = np.asarray([x for x in diffs if np.isfinite(x) and x != 0.0], dtype=np.float64)
    n = len(d)
    if n == 0:
        return {'n': 0, 'w_plus': float('nan'), 'p_greater': float('nan'),
                'p_two_sided': float('nan'), 'p_min_two_sided': float('nan')}
    ranks = _average_ranks(np.abs(d))
    w_obs = float(ranks[d > 0].sum())
    signs = np.array(list(itertools.product([0, 1], repeat=n)), dtype=bool)   # 2**n sign patterns
    w_all = (signs * ranks[None, :]).sum(axis=1)
    eps = 1e-9
    p_greater = float(np.mean(w_all >= w_obs - eps))
    p_less = float(np.mean(w_all <= w_obs + eps))
    return {'n': n, 'w_plus': w_obs, 'p_greater': p_greater,
            'p_two_sided': float(min(1.0, 2 * min(p_greater, p_less))),
            'p_min_two_sided': float(2.0 / 2 ** n)}


def percentile_ci(samples, level: float = 0.95):
    a = np.asarray(samples, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return float('nan'), float('nan')
    lo = (1 - level) / 2 * 100
    return float(np.percentile(a, lo)), float(np.percentile(a, 100 - lo))
