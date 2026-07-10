"""Candidate regressors + preprocessing + Optuna hyper-parameter spaces.

Each candidate is a full sklearn ``Pipeline`` (impute -> [scale] -> model) so
cross-validation never leaks. Every model gets median imputation with a
missing-indicator column (so trees can exploit *which* features were absent);
linear models and the MLP are additionally standardised. The dense features
(partner_count, protein-domain flags, COSMIC flags) carry no missing values, so
no indicator is added for them.

The zoo spans classic linear baselines, three sklearn tree ensembles, the three
leading gradient-boosting libraries (LightGBM, XGBoost, CatBoost), a neural-net
(MLP), and a stacking ensemble that blends the strongest boosters through a
Ridge meta-learner. Each tunable model exposes an ``optuna`` space; ``train.py``
tunes the chosen model with Optuna (Bayesian TPE search).
"""

from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              StackingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

from . import config

_RS = config.RANDOM_STATE


# --------------------------------------------------------------------------- #
# Preprocessing                                                                #
# --------------------------------------------------------------------------- #
def _pipe(model, scale: bool = False) -> Pipeline:
    """impute(median, +missing-indicator) -> [standardise] -> model."""
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    p = Pipeline(steps)
    p.set_output(transform="pandas")
    return p


# --------------------------------------------------------------------------- #
# Base gradient boosters (also reused as stacking base-learners)               #
# --------------------------------------------------------------------------- #
def _lgbm(**kw):
    return LGBMRegressor(random_state=_RS, n_jobs=-1, verbosity=-1, **kw)


def _xgb(**kw):
    return XGBRegressor(random_state=_RS, n_jobs=-1, tree_method="hist",
                        objective="reg:squarederror", verbosity=0, **kw)


def _cat(**kw):
    return CatBoostRegressor(random_state=_RS, verbose=0, allow_writing_files=False,
                             loss_function="RMSE", **kw)


def _hgb(**kw):
    return HistGradientBoostingRegressor(random_state=_RS, **kw)


# GPU-accelerated boosters (H100). device="cuda" (XGBoost) / task_type="GPU"
# (CatBoost) move tree construction onto the GPU; used for the enriched
# high-dimensional feature profile where they are markedly faster than CPU.
def _xgb_gpu(**kw):
    return XGBRegressor(random_state=_RS, tree_method="hist", device="cuda",
                        objective="reg:squarederror", verbosity=0, **kw)


def _cat_gpu(**kw):
    return CatBoostRegressor(random_state=_RS, verbose=0, allow_writing_files=False,
                             loss_function="RMSE", task_type="GPU", devices="0", **kw)


# --------------------------------------------------------------------------- #
# Optuna search spaces:  name -> (trial -> {param: value})                     #
# All keys are prefixed ``model__`` to address the pipeline's final estimator. #
# --------------------------------------------------------------------------- #
def _space_ridge(t):
    return {"model__alpha": t.suggest_float("alpha", 1e-2, 1e3, log=True)}


def _space_enet(t):
    return {"model__alpha": t.suggest_float("alpha", 1e-3, 1e1, log=True),
            "model__l1_ratio": t.suggest_float("l1_ratio", 0.05, 0.95)}


def _space_rf(t):
    return {"model__n_estimators": t.suggest_int("n_estimators", 300, 900),
            "model__max_depth": t.suggest_int("max_depth", 4, 24),
            "model__min_samples_leaf": t.suggest_int("min_samples_leaf", 2, 40),
            "model__max_features": t.suggest_float("max_features", 0.3, 1.0)}


def _space_et(t):
    return _space_rf(t)


def _space_hgb(t):
    return {"model__learning_rate": t.suggest_float("learning_rate", 1e-2, 3e-1, log=True),
            "model__max_iter": t.suggest_int("max_iter", 200, 900),
            "model__max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
            "model__min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 80),
            "model__l2_regularization": t.suggest_float("l2_regularization", 1e-3, 1e1, log=True)}


def _space_lgbm(t):
    return {"model__n_estimators": t.suggest_int("n_estimators", 300, 1200),
            "model__learning_rate": t.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
            "model__num_leaves": t.suggest_int("num_leaves", 15, 90),
            "model__min_child_samples": t.suggest_int("min_child_samples", 10, 80),
            "model__subsample": t.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
            "model__reg_lambda": t.suggest_float("reg_lambda", 1e-3, 1e1, log=True)}


def _space_xgb(t):
    return {"model__n_estimators": t.suggest_int("n_estimators", 300, 1200),
            "model__learning_rate": t.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
            "model__max_depth": t.suggest_int("max_depth", 3, 10),
            "model__min_child_weight": t.suggest_int("min_child_weight", 1, 20),
            "model__subsample": t.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
            "model__reg_lambda": t.suggest_float("reg_lambda", 1e-3, 1e1, log=True),
            "model__gamma": t.suggest_float("gamma", 1e-3, 5.0, log=True)}


def _space_cat(t):
    return {"model__iterations": t.suggest_int("iterations", 300, 1200),
            "model__learning_rate": t.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
            "model__depth": t.suggest_int("depth", 4, 10),
            "model__l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1e-1, 1e2, log=True),
            "model__random_strength": t.suggest_float("random_strength", 1e-3, 1e1, log=True)}


def _space_mlp(t):
    width = t.suggest_categorical("width", [64, 128, 256])
    depth = t.suggest_int("depth", 1, 3)
    return {"model__hidden_layer_sizes": tuple([width] * depth),
            "model__alpha": t.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "model__learning_rate_init": t.suggest_float("lr", 1e-4, 5e-3, log=True)}


# --------------------------------------------------------------------------- #
# Registry                                                                     #
# --------------------------------------------------------------------------- #
def candidates() -> dict:
    """name -> {'pipeline': Pipeline, 'optuna': callable|None}.

    ``optuna`` is a ``trial -> params`` function (None = nothing to tune).
    Order matters only cosmetically; selection is by CV metric in train.py.
    """
    stack_estimators = [
        ("lgbm", _pipe(_lgbm())),
        ("xgb", _pipe(_xgb())),
        ("hgb", _pipe(_hgb())),
    ]
    return {
        "Baseline (mean)": {
            "pipeline": _pipe(DummyRegressor(strategy="mean")),
            "optuna": None,
        },
        "Ridge": {
            "pipeline": _pipe(Ridge(random_state=_RS), scale=True),
            "optuna": _space_ridge,
        },
        "ElasticNet": {
            "pipeline": _pipe(ElasticNet(random_state=_RS, max_iter=5000), scale=True),
            "optuna": _space_enet,
        },
        "RandomForest": {
            "pipeline": _pipe(RandomForestRegressor(random_state=_RS, n_jobs=-1)),
            "optuna": _space_rf,
        },
        "ExtraTrees": {
            "pipeline": _pipe(ExtraTreesRegressor(random_state=_RS, n_jobs=-1)),
            "optuna": _space_et,
        },
        "HistGBM": {
            "pipeline": _pipe(_hgb()),
            "optuna": _space_hgb,
        },
        "LightGBM": {
            "pipeline": _pipe(_lgbm()),
            "optuna": _space_lgbm,
        },
        "XGBoost": {
            "pipeline": _pipe(_xgb()),
            "optuna": _space_xgb,
        },
        "CatBoost": {
            "pipeline": _pipe(_cat()),
            "optuna": _space_cat,
        },
        # GPU-accelerated boosters (H100). Same search spaces as their CPU
        # twins; selected explicitly for the enriched-feature GPU run.
        "XGBoostGPU": {
            "pipeline": _pipe(_xgb_gpu()),
            "optuna": _space_xgb,
        },
        "CatBoostGPU": {
            "pipeline": _pipe(_cat_gpu()),
            "optuna": _space_cat,
        },
        "MLP": {
            "pipeline": _pipe(MLPRegressor(random_state=_RS, max_iter=500,
                                           early_stopping=True, n_iter_no_change=15),
                              scale=True),
            "optuna": _space_mlp,
        },
        # Blends the three strongest boosters through a Ridge meta-learner; the
        # 5-fold internal stacking makes it robust but slower, so it is left
        # untuned (base learners already use sensible defaults).
        "StackingEnsemble": {
            "pipeline": _pipe(StackingRegressor(
                estimators=stack_estimators,
                final_estimator=Ridge(alpha=1.0, random_state=_RS),
                cv=5, n_jobs=-1, passthrough=False)),
            "optuna": None,
        },
    }


# =========================================================================== #
# Classification zoo — the same task framed as 4-class ordinal classification #
# =========================================================================== #
# Predict the TDL tier {0,1,2,3} directly instead of a continuous 0-3 score.
# The target is ~64% Tbio, so every classifier uses *balanced* class weights;
# otherwise the minority Tchem/Tclin tiers (the actionable ones) collapse and
# macro-F1 stays low. Same impute(+indicator)->[scale] preprocessing as the
# regressors, so the two framings differ only in the learning objective.
class _BalancedXGBClassifier(XGBClassifier):
    """XGBoost multiclass has no ``class_weight``; inject balanced per-sample
    weights at fit so it matches the other classifiers' imbalance handling."""

    def fit(self, X, y, **kw):
        if kw.get("sample_weight") is None:
            kw["sample_weight"] = compute_sample_weight("balanced", y)
        return super().fit(X, y, **kw)


def _logreg(**kw):
    return LogisticRegression(class_weight="balanced", max_iter=2000,
                              random_state=_RS, **kw)


def _rf_clf(**kw):
    return RandomForestClassifier(class_weight="balanced", random_state=_RS,
                                  n_jobs=-1, **kw)


def _et_clf(**kw):
    return ExtraTreesClassifier(class_weight="balanced", random_state=_RS,
                                n_jobs=-1, **kw)


def _hgb_clf(**kw):
    return HistGradientBoostingClassifier(class_weight="balanced",
                                          random_state=_RS, **kw)


def _lgbm_clf(**kw):
    return LGBMClassifier(class_weight="balanced", random_state=_RS,
                          n_jobs=-1, verbosity=-1, **kw)


def _xgb_clf(**kw):
    return _BalancedXGBClassifier(random_state=_RS, n_jobs=-1, tree_method="hist",
                                  objective="multi:softprob", num_class=4,
                                  verbosity=0, **kw)


def _cat_clf(**kw):
    return CatBoostClassifier(random_state=_RS, verbose=0, allow_writing_files=False,
                              auto_class_weights="Balanced",
                              loss_function="MultiClass", **kw)


def _xgb_clf_gpu(**kw):
    """Balanced GPU (H100) XGBoost classifier for the enriched, higher-dimensional
    classification run."""
    return _BalancedXGBClassifier(random_state=_RS, tree_method="hist", device="cuda",
                                  objective="multi:softprob", num_class=4,
                                  verbosity=0, **kw)


# Classifier Optuna spaces (compact; balanced weights fixed outside the search).
def _space_logreg(t):
    return {"model__C": t.suggest_float("C", 1e-3, 1e2, log=True)}


def _space_rf_clf(t):
    return _space_rf(t)


def _space_hgb_clf(t):
    return {"model__learning_rate": t.suggest_float("learning_rate", 1e-2, 3e-1, log=True),
            "model__max_iter": t.suggest_int("max_iter", 200, 900),
            "model__max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 63),
            "model__min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 80),
            "model__l2_regularization": t.suggest_float("l2_regularization", 1e-3, 1e1, log=True)}


def _space_lgbm_clf(t):
    return {"model__n_estimators": t.suggest_int("n_estimators", 300, 1200),
            "model__learning_rate": t.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
            "model__num_leaves": t.suggest_int("num_leaves", 15, 90),
            "model__min_child_samples": t.suggest_int("min_child_samples", 10, 80),
            "model__subsample": t.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
            "model__reg_lambda": t.suggest_float("reg_lambda", 1e-3, 1e1, log=True)}


def _space_xgb_clf(t):
    return {"model__n_estimators": t.suggest_int("n_estimators", 300, 1200),
            "model__learning_rate": t.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
            "model__max_depth": t.suggest_int("max_depth", 3, 10),
            "model__min_child_weight": t.suggest_int("min_child_weight", 1, 20),
            "model__subsample": t.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
            "model__reg_lambda": t.suggest_float("reg_lambda", 1e-3, 1e1, log=True)}


def _space_cat_clf(t):
    return {"model__iterations": t.suggest_int("iterations", 300, 1200),
            "model__learning_rate": t.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
            "model__depth": t.suggest_int("depth", 4, 10),
            "model__l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1e-1, 1e2, log=True)}


def classifier_candidates() -> dict:
    """name -> {'pipeline': Pipeline, 'optuna': callable|None} for the 4-class
    classification framing. Mirrors ``candidates()`` so the two tasks share
    preprocessing and differ only in the estimator/objective."""
    return {
        "LogReg": {
            "pipeline": _pipe(_logreg(), scale=True),
            "optuna": _space_logreg,
        },
        "RandomForestClf": {
            "pipeline": _pipe(_rf_clf()),
            "optuna": _space_rf_clf,
        },
        "ExtraTreesClf": {
            "pipeline": _pipe(_et_clf()),
            "optuna": _space_rf_clf,
        },
        "HistGBMClf": {
            "pipeline": _pipe(_hgb_clf()),
            "optuna": _space_hgb_clf,
        },
        "LightGBMClf": {
            "pipeline": _pipe(_lgbm_clf()),
            "optuna": _space_lgbm_clf,
        },
        "XGBoostClf": {
            "pipeline": _pipe(_xgb_clf()),
            "optuna": _space_xgb_clf,
        },
        "XGBoostClfGPU": {
            "pipeline": _pipe(_xgb_clf_gpu()),
            "optuna": _space_xgb_clf,
        },
        "CatBoostClf": {
            "pipeline": _pipe(_cat_clf()),
            "optuna": _space_cat_clf,
        },
    }
