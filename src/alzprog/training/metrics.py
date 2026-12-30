"""Classification metrics and paired bootstrap comparison of AUCs."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1 (chosen on validation data)."""
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0.0, 1.0))


def compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    two_classes = len(np.unique(y)) == 2
    return {
        "auc": roc_auc_score(y, p) if two_classes else float("nan"),
        "auprc": average_precision_score(y, p) if two_classes else float("nan"),
        "bacc": balanced_accuracy_score(y, pred) if two_classes else float("nan"),
        "sens": tp / max(tp + fn, 1),
        "spec": tn / max(tn + fp, 1),
        "f1": f1_score(y, pred, zero_division=0),
        "brier": brier_score_loss(y, p),
    }


def bootstrap_auc_diff(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap of AUC(a) - AUC(b) on the same subjects.

    Returns the observed difference, a 95 % percentile CI and a two-sided p-value
    (share of bootstrap differences on the other side of 0, doubled).
    """
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    diffs = np.asarray(diffs)
    obs = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    p_two = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "delta_auc": float(obs),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value": float(min(p_two, 1.0)),
    }
