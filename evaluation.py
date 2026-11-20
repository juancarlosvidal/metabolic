"""
Survey-weighted evaluation metrics for binary classifiers.

Every metric uses the NHANES survey weights, so it estimates performance in the U.S.
target population rather than in the (oversampled) NHANES sample.

Class-specific metrics are reported explicitly instead of averaged ones:
  sensitivity = weighted recall of the MetS class        (TP / (TP + FN))
  specificity = weighted recall of the non-MetS class    (TN / (TN + FP))
  ppv / npv   = weighted precision of each class
  balanced_accuracy = (sensitivity + specificity) / 2    (= macro-averaged recall)
Note: the support-weighted average recall (sklearn average='weighted') is identical to
accuracy, which is why it must not be reported as "recall".
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

EPS = 1e-15


def youden_threshold(y, p, w):
    """Threshold that maximizes the survey-weighted Youden index (sens + spec - 1)."""
    fpr, tpr, thr = roc_curve(y, p, sample_weight=w)
    j = tpr - fpr
    k = int(np.argmax(j[1:])) + 1  # skip the artificial +inf threshold
    return float(thr[k])


def weighted_metrics(y, p, w, threshold):
    """Survey-weighted discrimination, calibration and threshold metrics."""
    y = np.asarray(y).ravel().astype(int)
    p = np.asarray(p).ravel().astype(float)
    w = np.asarray(w).ravel().astype(float)
    w = w / w.sum()
    pred = (p >= threshold).astype(int)

    tp = w[(y == 1) & (pred == 1)].sum()
    fn = w[(y == 1) & (pred == 0)].sum()
    tn = w[(y == 0) & (pred == 0)].sum()
    fp = w[(y == 0) & (pred == 1)].sum()

    sens = tp / (tp + fn + EPS)
    spec = tn / (tn + fp + EPS)
    ppv = tp / (tp + fp + EPS)
    npv = tn / (tn + fn + EPS)
    pc = np.clip(p, 1e-7, 1 - 1e-7)

    return {
        "auc": roc_auc_score(y, p, sample_weight=w),
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "balanced_accuracy": (sens + spec) / 2,
        "accuracy": tp + tn,
        "f1": 2 * ppv * sens / (ppv + sens + EPS),
        "brier": np.sum(w * (p - y) ** 2),
        "log_loss": -np.sum(w * (y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "threshold": threshold,
        "prevalence": np.sum(w * y),
    }


def bootstrap_auc_diff(y, p_a, p_b, w, n_boot=1000, seed=0):
    """Paired bootstrap of the survey-weighted AUC difference (A - B) on the same subjects.

    Resamples individuals with replacement (not PSUs), so the interval ignores the
    clustering of the design; it is a pragmatic comparison of models.
    Returns (difference, 2.5th percentile, 97.5th percentile).
    """
    rng = np.random.default_rng(seed)
    y, p_a, p_b, w = map(lambda a: np.asarray(a).ravel(), (y, p_a, p_b, w))
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = (roc_auc_score(y[idx], p_a[idx], sample_weight=w[idx])
                    - roc_auc_score(y[idx], p_b[idx], sample_weight=w[idx]))
    diff = roc_auc_score(y, p_a, sample_weight=w) - roc_auc_score(y, p_b, sample_weight=w)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diff, lo, hi
