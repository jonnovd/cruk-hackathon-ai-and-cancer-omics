"""Candidate regressors + preprocessing + hyper-parameter search spaces.

Each candidate is a full sklearn ``Pipeline`` (imputation -> [scaling] -> model)
so cross-validation never leaks. Tree models get a missing-indicator column so
they can exploit *which* features were absent; linear models are additionally
standardised. ``partner_count`` is dense (0-filled) but flows through the same
median imputer harmlessly.
"""

from __future__ import annotations

from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lightgbm import LGBMRegressor

from . import config

_RS = config.RANDOM_STATE


def _pipe(model, scale: bool = False) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    p = Pipeline(steps)
    p.set_output(transform="pandas")
    return p


def candidates() -> dict:
    """name -> {'pipeline': Pipeline, 'params': dict|None (for RandomizedSearch)}."""
    return {
        "Baseline (mean)": {
            "pipeline": _pipe(DummyRegressor(strategy="mean")),
            "params": None,
        },
        "Ridge": {
            "pipeline": _pipe(Ridge(random_state=_RS), scale=True),
            "params": {"model__alpha": loguniform(1e-2, 1e3)},
        },
        "ElasticNet": {
            "pipeline": _pipe(ElasticNet(random_state=_RS, max_iter=5000), scale=True),
            "params": {"model__alpha": loguniform(1e-3, 1e1),
                       "model__l1_ratio": uniform(0.05, 0.9)},
        },
        "RandomForest": {
            "pipeline": _pipe(RandomForestRegressor(random_state=_RS, n_jobs=-1)),
            "params": {"model__n_estimators": randint(300, 900),
                       "model__max_depth": randint(4, 20),
                       "model__min_samples_leaf": randint(2, 40),
                       "model__max_features": uniform(0.4, 0.6)},
        },
        "ExtraTrees": {
            "pipeline": _pipe(ExtraTreesRegressor(random_state=_RS, n_jobs=-1)),
            "params": {"model__n_estimators": randint(300, 900),
                       "model__max_depth": randint(4, 24),
                       "model__min_samples_leaf": randint(2, 40),
                       "model__max_features": uniform(0.4, 0.6)},
        },
        "HistGBM": {
            "pipeline": _pipe(HistGradientBoostingRegressor(random_state=_RS)),
            "params": {"model__learning_rate": loguniform(1e-2, 3e-1),
                       "model__max_iter": randint(200, 800),
                       "model__max_leaf_nodes": randint(15, 63),
                       "model__min_samples_leaf": randint(10, 60),
                       "model__l2_regularization": loguniform(1e-3, 1e1)},
        },
        "LightGBM": {
            "pipeline": _pipe(LGBMRegressor(random_state=_RS, n_jobs=-1, verbosity=-1)),
            "params": {"model__n_estimators": randint(300, 1000),
                       "model__learning_rate": loguniform(1e-2, 2e-1),
                       "model__num_leaves": randint(15, 63),
                       "model__min_child_samples": randint(10, 60),
                       "model__subsample": uniform(0.7, 0.3),
                       "model__colsample_bytree": uniform(0.7, 0.3),
                       "model__reg_lambda": loguniform(1e-3, 1e1)},
        },
    }
