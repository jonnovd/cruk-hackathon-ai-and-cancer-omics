"""Smoke tests for the druggability regression pipeline.

Exercise the real data loader, the metric helpers and a fast model fit on the
real merged table. No network; runs in a few seconds.
"""

import numpy as np
import pandas as pd

from src import config
from src.data import load_dataset
from src.metrics import regression_metrics, classification_metrics, to_tier
from src.models import candidates, classifier_candidates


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


def test_enriched_feature_schema():
    """The enriched feature set must include the domain + COSMIC families."""
    assert len(config.FEATURES) == 30
    for f in ["Kinase_domain", "GPCR_domain", "Ion_channel_domain",
              "is_cancer_census", "mis_z", "lof_z"]:
        assert f in config.FEATURES
    # Dense features carry no missing values (absence == real 0).
    assert set(config.DENSE_FEATURES).issubset(set(config.FEATURES))
    assert set(config.SPARSE_FEATURES).isdisjoint(set(config.DENSE_FEATURES))


def test_model_zoo_registry():
    """The advanced model zoo must be registered with Optuna spaces."""
    c = candidates()
    for name in ["Ridge", "ElasticNet", "RandomForest", "ExtraTrees", "HistGBM",
                 "LightGBM", "XGBoost", "CatBoost", "MLP", "StackingEnsemble"]:
        assert name in c, f"missing model {name}"
        assert "pipeline" in c[name] and "optuna" in c[name]


def test_xgboost_fits_and_predicts_on_slice():
    """A slice fit of XGBoost must produce in-range predictions."""
    ds = load_dataset()
    sl = slice(0, 2000)
    pipe = candidates()["XGBoost"]["pipeline"]
    pipe.fit(ds.X.iloc[sl], ds.y[sl])
    p = pipe.predict(ds.X.iloc[sl])
    assert np.isfinite(p).all()
    assert set(to_tier(p)).issubset({0, 1, 2, 3})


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


# --------------------------------------------------------------------------- #
# Classification framing + reorganised package layout                         #
# --------------------------------------------------------------------------- #
def test_reorganised_packages_import():
    """Task modules live in src.regression / src.classification subpackages."""
    from src.regression import train, evaluate, visualize, score, compare_runs
    from src.classification import classify
    assert "full" in train.train.__code__.co_varnames  # --full option present
    assert classify.OUTPUT_DIR.name == "output_clf"


def test_classifier_zoo_registry():
    """The classification zoo must be registered with balanced weights + spaces."""
    c = classifier_candidates()
    for name in ["LogReg", "RandomForestClf", "ExtraTreesClf", "HistGBMClf",
                 "LightGBMClf", "XGBoostClf", "CatBoostClf"]:
        assert name in c, f"missing classifier {name}"
        assert "pipeline" in c[name] and "optuna" in c[name]


def test_classification_metrics_macro_f1():
    """classification_metrics returns per-class + macro F1 in [0, 1]."""
    m = classification_metrics([0, 1, 2, 3, 1, 1], [0, 1, 2, 2, 1, 0])
    for k in ["accuracy", "macro_f1", "weighted_f1", "quadratic_kappa", "per_class_f1"]:
        assert k in m
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert set(m["per_class_f1"]) == {"Tdark", "Tbio", "Tchem", "Tclin"}


def test_balanced_xgb_classifier_fits_and_predicts_proba():
    """The balanced XGB wrapper produces a 4-column probability matrix."""
    ds = load_dataset()
    sl = slice(0, 2000)
    pipe = classifier_candidates()["XGBoostClf"]["pipeline"]
    pipe.fit(ds.X.iloc[sl], ds.y[sl])
    proba = pipe.predict_proba(ds.X.iloc[sl])
    assert proba.shape[1] == len(np.unique(ds.y[sl]))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)


# --------------------------------------------------------------------------- #
# Enriched profile, evidence families, TCRD dump parsing                      #
# --------------------------------------------------------------------------- #
def test_enriched_feature_accounting():
    """ENRICHED_FEATURES is the sum of its component families (81)."""
    n = len(config.ENRICHED_FEATURES)
    parts = (30 + len(config.GNOMAD_EXTRA_FEATURES) + len(config.TCRD_FEATURES)
             + len(config.TCRD_DRUG_POTENCY_FEATURES) + len(config.COSMIC_CNA_FEATURES)
             + len(config.COSMIC_NC_FEATURES) + len(config.TCRD_DRUG_COUNT_FEATURES)
             + len(config.PPI_FEATURES) + len(config.TCRD_GO_FEATURES))
    assert n == parts, f"{n} != {parts}"
    assert len(config.ENRICHED_FEATURES) == len(set(config.ENRICHED_FEATURES))  # unique


def test_every_enriched_feature_maps_to_a_family():
    """Explainability requires every feature to have an evidence family."""
    unmapped = [f for f in config.ENRICHED_FEATURES
                if config.feature_family(f) == "Other"]
    assert not unmapped, f"unmapped features: {unmapped}"


def test_tcrd_known_schemas_field_counts():
    """The hardcoded TCRD schemas match the verified dump layout."""
    from src.tcrd_extract import KNOWN_COLUMNS
    assert len(KNOWN_COLUMNS["protein"]) == 13
    assert KNOWN_COLUMNS["protein"][6] == "sym"
    assert len(KNOWN_COLUMNS["tdl_info"]) == 11
    assert "number_value" in KNOWN_COLUMNS["tdl_info"]


def test_mysql_values_tuple_parser_handles_quoted_commas():
    """The dump tuple splitter respects quotes/escapes (commas inside strings)."""
    from src.tcrd_extract import _split_tuples, _coerce_scalar
    # mysqldump escapes an embedded quote as \' (backslash), as in the real dump.
    rows = list(_split_tuples(r"(1,'a, b',NULL,3.5),(2,'x\'y',7,NULL)"))
    assert len(rows) == 2
    assert [_coerce_scalar(f) for f in rows[0]] == ["1", "a, b", None, "3.5"]
    assert _coerce_scalar(rows[1][1]) == "x'y"      # escaped quote
