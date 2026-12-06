"""Tiny self-check for the metric code: python test_metrics.py"""
import numpy as np
from ink_ood import ood_metrics

# ID scores all above OOD: perfect detection. AURC averages the OOD fraction over all
# coverages, so it is 0 only at the first 5 points: (0+0+0+0+0+1/6+2/7)/7
a, r, f = ood_metrics(np.array([0.9, 0.8, 0.7, 0.6, 0.5]), np.array([0.1, 0.2]))
assert abs(a - 1.0) < 1e-9 and abs(f) < 1e-9, (a, r, f)
assert abs(r - (1 / 6 + 2 / 7) / 7) < 1e-9, r

# reversed: OOD above ID -> AUROC 0, FPR@TPR80 = 1
a, r, f = ood_metrics(np.array([0.1, 0.2]), np.array([0.9, 0.8, 0.7, 0.6, 0.5]))
assert abs(a) < 1e-9 and abs(f - 1.0) < 1e-9, (a, r, f)

# range check on random scores
rng = np.random.default_rng(0)
a, r, f = ood_metrics(rng.normal(1, 1, 300), rng.normal(0, 1, 100))
assert 0 <= a <= 1 and 0 <= r <= 1 and 0 <= f <= 1
assert 0.5 < a < 1, a
print("test_metrics ok", a, r, f)
