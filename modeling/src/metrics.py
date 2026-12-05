"""Classification metrics with bootstrap confidence intervals.

ASSUMPTION: events are resampled one by one (iid bootstrap). Events on the same day share
market news, but the labels are abnormal returns, so we treat them as independent here.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score


def score(y_sign, prob, ar):
    """y_sign: 1 if abnormal return > 0; prob: predicted P(up); ar: abnormal return value."""
    return {"auc": roc_auc_score(y_sign, prob),
            "accuracy": accuracy_score(y_sign, prob > 0.5),
            "ic": spearmanr(prob, ar).statistic}


def score_with_ci(y_sign, prob, ar, n_boot=2000, level=0.95, seed=0):
    """Point estimates plus percentile bootstrap CIs, as {metric: (value, low, high)}."""
    y_sign, prob, ar = map(np.asarray, (y_sign, prob, ar))
    point = score(y_sign, prob, ar)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in point}
    for _ in range(n_boot):
        i = rng.integers(0, len(y_sign), len(y_sign))
        if y_sign[i].min() == y_sign[i].max():
            continue  # AUC needs both classes
        for k, v in score(y_sign[i], prob[i], ar[i]).items():
            boot[k].append(v)
    a = (1 - level) / 2
    return {k: (point[k], np.quantile(boot[k], a), np.quantile(boot[k], 1 - a)) for k in point}
