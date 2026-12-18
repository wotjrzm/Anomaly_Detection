"""
Evaluation metrics (PROJECT_PLAN.md sections 7-8).

- AUPRC per fraud subset: all normals + only that subset's frauds.
- Recall@K per hour: in every test hour the K highest-scored transactions become alerts; recall of a
  subset = alerted frauds of the subset / frauds of the subset. Alerts are computed once over all test
  transactions, so familiar and novel frauds compete for the same alert budget.
- Bootstrap CIs over runs, and a paired bootstrap of Recall@K between two models on the same frauds.
"""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def subset_auprc(y, scores, fraud_subset):
    keep = (y == 0) | fraud_subset
    if fraud_subset.sum() == 0:
        return float("nan")
    return float(average_precision_score(y[keep], scores[keep]))


def subset_auroc(y, scores, fraud_subset):
    keep = (y == 0) | fraud_subset
    if fraud_subset.sum() == 0:
        return float("nan")
    return float(roc_auc_score(y[keep], scores[keep]))


def hourly_alerts(scores, hours, k):
    """Boolean mask: is the transaction among the top-k scores of its hour?"""
    order = np.lexsort((-scores, hours))           # by hour, then score descending
    sorted_hours = hours[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_hours)) + 1]
    rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    alert = np.zeros(len(scores), dtype=bool)
    alert[order[rank < k]] = True
    return alert


def recall_at_k(alerts, fraud_subset):
    n = int(fraud_subset.sum())
    return float(alerts[fraud_subset].mean()) if n else float("nan")


def evaluate_scores(y, scores, hours, subsets, ks):
    """Metrics of one model on one test split for every fraud subset."""
    alerts = {k: hourly_alerts(scores, hours, k) for k in ks}
    out = {}
    for name, mask in subsets.items():
        out[name] = {"n_fraud": int(mask.sum()),
                     "auprc": subset_auprc(y, scores, mask),
                     "auroc": subset_auroc(y, scores, mask),
                     **{f"recall@{k}": recall_at_k(alerts[k], mask) for k in ks}}
    return out, alerts


def best_f1_threshold(y, scores):
    """F1-maximising threshold. Call with validation data only."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def bootstrap_mean_ci(values, n_boot=1000, seed=0, alpha=0.05):
    values = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_recall(caught_a, caught_b, n_boot=1000, seed=0, alpha=0.05):
    """
    caught_a / caught_b: boolean arrays over the same frauds (pooled over runs is fine).
    Returns mean difference (a - b), its CI and the share of resamples with diff <= 0.
    """
    a, b = np.asarray(caught_a, float), np.asarray(caught_b, float)
    if len(a) == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_le_0": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {"diff": float(a.mean() - b.mean()), "lo": float(np.quantile(diffs, alpha / 2)),
            "hi": float(np.quantile(diffs, 1 - alpha / 2)), "p_le_0": float((diffs <= 0).mean()),
            "n": int(len(a))}

