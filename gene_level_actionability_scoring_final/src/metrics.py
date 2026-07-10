"""Regression + ordinal metrics for the 0-3 druggability target.

Because the target is an ordinal tier predicted by regression, we report both
continuous-error metrics (MAE/RMSE/R2/Spearman) and, after rounding the
prediction to the nearest tier, ordinal-classification metrics (accuracy,
quadratic-weighted kappa, within-1-tier accuracy).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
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
