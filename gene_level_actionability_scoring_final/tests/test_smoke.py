"""Smoke tests for the druggability regression pipeline.

Exercise the real data loader, the metric helpers and a fast model fit on the
real merged table. No network; runs in a few seconds.
"""

import numpy as np
import pandas as pd

from src import config
from src.data import load_dataset
from src.metrics import regression_metrics, to_tier
from src.models import candidates


def test_merged_features_exists_and_has_schema():
    assert config.MERGED_FILE.exists(), "run `python -m src.merge_features` first"
    cols = pd.read_csv(config.MERGED_FILE, nrows=1).columns
    for c in [config.ID_COLUMN, *config.FEATURES, config.TARGET]:
        assert c in cols, f"missing column {c}"


def test_load_dataset_splits_labelled_and_parses_na():
    ds = load_dataset()
    assert len(ds.labelled) + len(ds.unlabelled) == len(ds.frame)
    assert set(np.unique(ds.y)) <= {0, 1, 2, 3}
    assert len(ds.X) == len(ds.y) > 0
    # 'N/A' markers must have become real NaNs (float dtype), not strings.
    assert ds.X["Conservation"].dtype.kind == "f"
    assert ds.frame[config.TARGET].isna().sum() == len(ds.unlabelled)


def test_to_tier_clips_to_valid_range():
    assert list(to_tier([-1.0, 0.4, 1.6, 2.5, 9.0])) == [0, 0, 2, 2, 3]


def test_regression_metrics_keys():
    m = regression_metrics([0, 1, 2, 3], [0.1, 1.2, 1.8, 2.9])
    for k in ["MAE", "RMSE", "R2", "Spearman", "quadratic_kappa", "within_1_tier"]:
        assert k in m


def test_lightgbm_beats_mean_baseline_in_cv():
    """A gradient-boosted model must beat the predict-the-mean baseline on RMSE."""
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    ds = load_dataset()
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    base = np.full(len(ds.y), ds.y.mean())
    pred = cross_val_predict(candidates()["LightGBM"]["pipeline"], ds.X, ds.y, cv=cv)
    base_rmse = np.sqrt(np.mean((ds.y - base) ** 2))
    model_rmse = np.sqrt(np.mean((ds.y - pred) ** 2))
    assert model_rmse < base_rmse, f"model RMSE {model_rmse:.3f} !< baseline {base_rmse:.3f}"
