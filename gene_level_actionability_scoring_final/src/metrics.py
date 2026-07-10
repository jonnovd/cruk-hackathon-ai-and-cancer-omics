"""Regression + ordinal metrics for the 0-3 druggability target.

Because the target is an ordinal tier predicted by regression, we report both
continuous-error metrics (MAE/RMSE/R2/Spearman) and, after rounding the
prediction to the nearest tier, ordinal-classification metrics (accuracy,
quadratic-weighted kappa, within-1-tier accuracy).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)

from . import config


def to_tier(y_pred) -> np.ndarray:
    """Round a continuous prediction to the nearest valid tier {0,1,2,3}."""
    return np.clip(np.rint(np.asarray(y_pred, float)),
                   config.TARGET_MIN, config.TARGET_MAX).astype(int)


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    tier = to_tier(y_pred)
    yt = y_true.astype(int)
    rho = spearmanr(y_true, y_pred).statistic if len(np.unique(y_pred)) > 1 else 0.0
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "Spearman": float(rho),
        "tier_accuracy": float(accuracy_score(yt, tier)),
        "within_1_tier": float(np.mean(np.abs(yt - tier) <= 1)),
        "quadratic_kappa": float(cohen_kappa_score(yt, tier, weights="quadratic",
                                                   labels=[0, 1, 2, 3])),
    }


def classification_metrics(y_true, y_pred) -> dict:
    """Ordinal-tier classification metrics for the 0-3 target.

    ``y_pred`` is an integer tier (native classifier output, or a rounded
    regression prediction). Macro-F1 is the headline: it weights all four tiers
    equally, so it rewards resolving the rare Tchem/Tclin classes rather than the
    majority-Tbio shortcut that accuracy favours. Reported alongside weighted-F1,
    per-class F1, accuracy and quadratic-weighted kappa.
    """
    yt = np.asarray(y_true, float).astype(int)
    yp = np.asarray(y_pred, float).astype(int)
    labels = [0, 1, 2, 3]
    per_class = f1_score(yt, yp, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
        "quadratic_kappa": float(cohen_kappa_score(yt, yp, weights="quadratic", labels=labels)),
        "per_class_f1": {config.TIER_NAMES[k]: float(per_class[k]) for k in labels},
    }


def per_tier_mae(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    out = {}
    for k in range(4):
        m = y_true.astype(int) == k
        out[config.TIER_NAMES[k]] = {
            "n": int(m.sum()),
            "MAE": float(np.mean(np.abs(y_true[m] - y_pred[m]))) if m.any() else None,
            "mean_prediction": float(np.mean(y_pred[m])) if m.any() else None,
        }
    return out
