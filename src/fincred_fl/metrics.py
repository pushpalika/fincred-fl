"""Evaluation metrics suited to imbalanced credit risk data, plus fairness checks."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                           threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        # PR-AUC is the headline metric for imbalanced default prediction.
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both else float("nan"),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
    }


def fairness_metrics(y_true: np.ndarray, y_prob: np.ndarray, protected: np.ndarray,
                     threshold: float = 0.5) -> Dict[str, Optional[float]]:
    """Group fairness between a protected group and everyone else.

    Here a positive prediction means "predicted to default" (an adverse outcome).
    - adverse_rate_ratio: protected adverse rate / reference adverse rate
      (1.0 = parity; the "four-fifths rule" is often read as staying within 0.8-1.25).
    - demographic_parity_diff: difference in adverse prediction rates.
    - equal_opportunity_diff: difference in true positive rates.
    - fpr_diff: difference in false positive rates (good borrowers wrongly flagged).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    protected = np.asarray(protected).astype(bool)

    def rate(mask):
        return float(y_pred[mask].mean()) if mask.any() else None

    def tpr(mask):
        m = mask & (y_true == 1)
        return float(y_pred[m].mean()) if m.any() else None

    def fpr(mask):
        m = mask & (y_true == 0)
        return float(y_pred[m].mean()) if m.any() else None

    p, r = protected, ~protected
    rp, rr = rate(p), rate(r)

    def diff(a, b):
        return None if a is None or b is None else a - b

    return {
        "protected_share": float(p.mean()),
        "protected_adverse_rate": rp,
        "reference_adverse_rate": rr,
        "adverse_rate_ratio": (rp / rr) if rp is not None and rr else None,
        "demographic_parity_diff": diff(rp, rr),
        "equal_opportunity_diff": diff(tpr(p), tpr(r)),
        "fpr_diff": diff(fpr(p), fpr(r)),
    }
