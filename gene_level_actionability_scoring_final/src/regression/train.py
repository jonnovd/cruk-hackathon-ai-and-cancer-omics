"""Train the best druggability regressor from data/merged_features.csv.

Pipeline (fully traceable — every step is logged and every artifact saved):

  1. Load the merged table; use the labelled genes (TDL_target present).
  2. Compare 7 candidate models with 5-fold stratified out-of-fold (OOF) CV.
  3. Pick the best by mean-absolute-error, then randomised-search its
     hyper-parameters (same CV).
  4. Recompute honest OOF predictions with the tuned model.
  5. Refit on all labelled genes -> production model.
  6. Permutation + native/SHAP feature importance.

Artifacts:
  models/druggability_regressor.joblib   final tuned pipeline
  outputs/model_selection.csv            per-candidate CV metrics
  outputs/oof_predictions.csv            per-gene OOF prediction (winner)
  outputs/feature_importance.csv         permutation (+ native/SHAP) importance
  outputs/model_report.json              full provenance + metrics + best params
"""

from __future__ import annotations

import argparse
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score

import optuna

from .. import config, models
from ..data import load_dataset
from ..metrics import regression_metrics, per_tier_mae, to_tier
from ..utils import log, ensure_parent, write_json, start_log, close_log

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# Out-of-fold prediction                                                       #
# --------------------------------------------------------------------------- #
def oof_predict(pipeline, X: pd.DataFrame, y: np.ndarray, cv) -> tuple[np.ndarray, list[dict]]:
    """Return pooled out-of-fold predictions and the per-fold metric dicts."""
    oof = np.zeros(len(X), dtype=float)
    fold_metrics = []
    for tr, te in cv.split(X, y):
        est = clone(pipeline)
        est.fit(X.iloc[tr], y[tr])
        pred = est.predict(X.iloc[te])
        oof[te] = pred
        fold_metrics.append(regression_metrics(y[te], pred))
    return oof, fold_metrics


def cv_summary(fold_metrics: list[dict]) -> dict:
    """mean±std across folds for the headline metrics (+ kappa/tier accuracy)."""
    keys = config.HEADLINE_METRICS + ["quadratic_kappa", "tier_accuracy", "within_1_tier"]
    return {k: {"mean": float(np.mean([fm[k] for fm in fold_metrics])),
                "std": float(np.std([fm[k] for fm in fold_metrics]))} for k in keys}


# --------------------------------------------------------------------------- #
# Model selection                                                              #
# --------------------------------------------------------------------------- #
def compare_models(X, y, cv) -> pd.DataFrame:
    rows = []
    for name, spec in models.candidates().items():
        oof, fold_metrics = oof_predict(spec["pipeline"], X, y, cv)
        m = regression_metrics(y, oof)
        m["model"] = name
        m["MAE_fold_std"] = float(np.std([fm["MAE"] for fm in fold_metrics]))
        rows.append(m)
        log(f"  {name:<16} MAE={m['MAE']:.4f}±{m['MAE_fold_std']:.4f}  "
            f"RMSE={m['RMSE']:.4f}  R2={m['R2']:.3f}  "
            f"kappa={m['quadratic_kappa']:.3f}  tierAcc={m['tier_accuracy']:.3f}")
    cols = ["model", "MAE", "MAE_fold_std", "RMSE", "R2", "Spearman",
            "quadratic_kappa", "tier_accuracy", "within_1_tier"]
    return pd.DataFrame(rows)[cols].sort_values(config.PRIMARY_METRIC).reset_index(drop=True)


def tune(name, X, y, cv):
    """Optuna (Bayesian TPE) tune of ``name``'s hyper-parameters against the
    primary CV metric. Returns the refit best pipeline and its best params."""
    spec = models.candidates()[name]
    space = spec.get("optuna")
    base = spec["pipeline"]
    if space is None:
        return clone(base), {}

    def objective(trial):
        params = space(trial)
        est = clone(base).set_params(**params)
        # Folds run sequentially (n_jobs=1) so each estimator can use all cores
        # via its own internal parallelism. Parallelising BOTH the CV folds and
        # the (RF/ET/booster) internals oversubscribes the machine badly
        # (128 folds x 128 threads) and slows tuning by ~10x.
        scores = cross_val_score(est, X, y, scoring=config.TUNE_SCORING,
                                 cv=cv, n_jobs=1, error_score="raise")
        return -float(np.mean(scores))  # minimise RMSE

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=config.OPTUNA_TRIALS, show_progress_bar=False)

    best = {k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in study.best_params.items()}
    tuned = clone(base).set_params(**space(_FrozenTrial(study.best_params)))
    log(f"  tuned {name}: best CV {config.PRIMARY_METRIC}={study.best_value:.4f} "
        f"over {config.OPTUNA_TRIALS} trials  ·  best params: {best}")
    return tuned, best


class _FrozenTrial:
    """Replays fixed params through a space() function to rebuild the estimator
    kwargs (categoricals/derived shapes) exactly as Optuna sampled them."""
    def __init__(self, params: dict):
        self._p = params

    def suggest_float(self, name, *a, **k):
        return self._p[name]

    def suggest_int(self, name, *a, **k):
        return self._p[name]

    def suggest_categorical(self, name, *a, **k):
        return self._p[name]


# --------------------------------------------------------------------------- #
# Feature importance                                                           #
# --------------------------------------------------------------------------- #
def feature_importance(final_pipe, X, y) -> pd.DataFrame:
    # n_jobs=1: the estimator already parallelises predict internally, so
    # parallelising the permutation loop on top would oversubscribe the cores.
    perm = permutation_importance(final_pipe, X, y, scoring=config.TUNE_SCORING,
                                  n_repeats=20, random_state=config.RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({
        "feature": config.FEATURES,
        "perm_importance": perm.importances_mean,
        "perm_std": perm.importances_std,
    })
    # Native tree importance (aligned to transformed columns) collapsed to inputs.
    try:
        model = final_pipe.named_steps["model"]
        tnames = list(final_pipe[:-1].get_feature_names_out())
        if hasattr(model, "feature_importances_"):
            native = pd.Series(model.feature_importances_, index=tnames)
            imp["native_importance"] = [
                float(native.get(f, 0.0) + native.get(f"missingindicator_{f}", 0.0))
                for f in config.FEATURES]
    except Exception as exc:
        log(f"native importance skipped: {exc}")

    # SHAP mean-|value| per input feature. Restricted to gradient-boosting
    # models: exact TreeExplainer is fast on their shallow, regularised trees but
    # pathologically slow (hours) on deep, unpruned RandomForest/ExtraTrees, which
    # would stall the sweep. Permutation importance above covers every model.
    _SHAP_OK = ("HistGradientBoosting", "LGBM", "XGB", "CatBoost")
    try:
        import shap
        model = final_pipe.named_steps["model"]
        if hasattr(model, "feature_importances_") and \
                any(k in type(model).__name__ for k in _SHAP_OK):
            Xt = final_pipe[:-1].transform(X)
            tnames = list(final_pipe[:-1].get_feature_names_out())
            bg = Xt.sample(min(2000, len(Xt)), random_state=config.RANDOM_STATE)
            expl = shap.TreeExplainer(model)
            sv = np.abs(expl.shap_values(bg)).mean(axis=0)
            shap_ser = pd.Series(sv, index=tnames)
            imp["shap_mean_abs"] = [
                float(shap_ser.get(f, 0.0) + shap_ser.get(f"missingindicator_{f}", 0.0))
                for f in config.FEATURES]
        else:
            log(f"SHAP skipped for {type(model).__name__} (not a gradient booster)")
    except Exception as exc:
        log(f"SHAP importance skipped: {exc}")

    tot = imp["perm_importance"].clip(lower=0).sum()
    imp["perm_weight"] = imp["perm_importance"].clip(lower=0) / tot if tot > 0 else 0.0
    return imp.sort_values("perm_importance", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def train(version: int | None = None, model_name: str | None = None,
          full: bool = False) -> int:
    """Train one versioned run.

    ``model_name=None`` -> compare every candidate by CV and tune the winner
    (full model-selection run). ``model_name='XGBoost'`` (etc.) -> skip the
    bake-off and train/tune exactly that model, so it gets its own traceable
    ``output_<version>`` — this is how output_2/output_3/... are produced,
    one model family per run.

    ``full=True`` additionally runs evaluate -> score -> visualize on the run
    so its ``output_<version>`` is self-complete (in-sample metrics, genome-wide
    predictions, and all figures), not just the training artifacts.
    """
    version = version if version is not None else config.next_version()
    run = config.run_dirs(version)
    for d in (run["output_dir"], run["model_dir"], run["figure_dir"], run["log_dir"]):
        d.mkdir(parents=True, exist_ok=True)
    start_log("train", log_dir=run["log_dir"])
    log(f"=== TRAINING RUN version {version}  ->  models/{run['model_dir'].name}  +  "
        f"outputs/{run['output_dir'].name} ===")

    ds = load_dataset()
    X, y, genes = ds.X, ds.y, ds.genes
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    if model_name is None:
        log(f"Comparing {len(models.candidates())} models ({config.CV_FOLDS}-fold stratified OOF)...")
        board = compare_models(X, y, cv)
        board.to_csv(run["model_selection"], index=False)
        best_name = board.iloc[0]["model"]
        log(f"Best model by {config.PRIMARY_METRIC}: {best_name} "
            f"(RMSE={board.iloc[0]['RMSE']:.4f})")
    else:
        if model_name not in models.candidates():
            raise ValueError(f"Unknown model '{model_name}'. "
                             f"Choose from: {list(models.candidates())}")
        best_name = model_name
        log(f"Single-model run: {best_name} (skipping the bake-off)")
        # Still record this model's untuned CV baseline for provenance.
        oof0, fm0 = oof_predict(models.candidates()[best_name]["pipeline"], X, y, cv)
        board = pd.DataFrame([{**regression_metrics(y, oof0), "model": best_name,
                               "MAE_fold_std": float(np.std([f["MAE"] for f in fm0]))}])
        board = board[["model", "MAE", "MAE_fold_std", "RMSE", "R2", "Spearman",
                       "quadratic_kappa", "tier_accuracy", "within_1_tier"]]
        board.to_csv(run["model_selection"], index=False)

    log(f"Tuning {best_name} with Optuna ({config.OPTUNA_TRIALS} TPE trials)...")
    tuned, best_params = tune(best_name, X, y, cv)

    log("Honest OOF with the tuned model (5-fold stratified cross-validation)...")
    oof, fold_metrics = oof_predict(tuned, X, y, cv)
    m = regression_metrics(y, oof)
    summary = cv_summary(fold_metrics)
    log("Cross-validated headline metrics (pooled OOF | per-fold mean±std):")
    for k in config.HEADLINE_METRICS:
        log(f"    {k:<9} {m[k]:+.4f}   |   {summary[k]['mean']:+.4f} ± {summary[k]['std']:.4f}")
    log(f"    (ordinal) quadratic_kappa={m['quadratic_kappa']:.3f}  "
        f"tier_accuracy={m['tier_accuracy']:.3f}  within_1_tier={m['within_1_tier']:.3f}")

    # Dedicated cross-validation metrics report (MAE/RMSE/R2/Spearman + ordinal).
    fold_df = pd.DataFrame([{"fold": i + 1, **{k: fm[k] for k in
                            config.HEADLINE_METRICS + ["quadratic_kappa", "tier_accuracy", "within_1_tier"]}}
                            for i, fm in enumerate(fold_metrics)])
    mean_row = {"fold": "mean", **{c: fold_df[c].mean() for c in fold_df.columns if c != "fold"}}
    std_row = {"fold": "std", **{c: fold_df[c].std() for c in fold_df.columns if c != "fold"}}
    pooled_row = {"fold": "pooled_OOF", **{k: m[k] for k in
                  config.HEADLINE_METRICS + ["quadratic_kappa", "tier_accuracy", "within_1_tier"]}}
    pd.concat([fold_df, pd.DataFrame([mean_row, std_row, pooled_row])], ignore_index=True)\
        .to_csv(run["cv_csv"], index=False)
    write_json(run["cv_json"], {
        "run_version": version,
        "validation": f"{config.CV_FOLDS}-fold stratified cross-validation (out-of-fold)",
        "data_source": str(config.MERGED_FILE.relative_to(config.PROJECT_ROOT)),
        "best_model": best_name,
        "n_labelled_genes": int(len(X)),
        "headline_metrics_pooled_oof": {k: m[k] for k in config.HEADLINE_METRICS},
        "headline_metrics_per_fold_mean_std": {k: summary[k] for k in config.HEADLINE_METRICS},
        "ordinal_metrics_pooled_oof": {k: m[k] for k in
                                       ["quadratic_kappa", "tier_accuracy", "within_1_tier"]},
        "per_fold": fold_df.to_dict(orient="records"),
    })
    log(f"Saved cross-validation metrics: {run['cv_csv'].name}, {run['cv_json'].name}")

    # Save OOF predictions (with tier rounding + rank).
    oof_df = pd.DataFrame({
        "gene": genes.values, "true_tier": y, "true_TDL": [config.TIER_NAMES[k] for k in y],
        "pred_druggability": np.round(oof, 4),
        "pred_tier": to_tier(oof),
        "pred_TDL": [config.TIER_NAMES[k] for k in to_tier(oof)],
        "abs_error": np.round(np.abs(y - oof), 4),
    }).sort_values("pred_druggability", ascending=False)
    oof_df.to_csv(run["oof"], index=False)

    # Final production model on all labelled genes.
    log("Refitting tuned model on all labelled genes...")
    final = clone(tuned)
    final.fit(X, y)
    joblib.dump(final, run["model_file"])

    log("Computing feature importance (permutation)...")
    imp = feature_importance(final, X, y)
    imp.to_csv(run["importance"], index=False)
    log("Importance (permutation, rise in RMSE):\n" + imp.to_string(index=False))

    report = {
        "run_version": version,
        "model_dir": f"models/{run['model_dir'].name}",
        "output_dir": f"outputs/{run['output_dir'].name}",
        "task": "Predict gene druggability (TCRD TDL 0-3) as REGRESSION",
        "data_source": str(config.MERGED_FILE.relative_to(config.PROJECT_ROOT)),
        "features": config.FEATURES,
        "target": config.TARGET,
        "tiers": config.TIER_LONG,
        "n_labelled": int(len(X)),
        "n_unlabelled": int(len(ds.unlabelled)),
        "label_distribution": {config.TIER_NAMES[k]: int((y == k).sum()) for k in range(4)},
        "feature_completeness": {c: float(X[c].notna().mean()) for c in config.FEATURES},
        "cv_folds": config.CV_FOLDS,
        "model_selection": board.to_dict(orient="records"),
        "best_model": best_name,
        "best_hyperparameters": best_params,
        "validation": f"{config.CV_FOLDS}-fold stratified cross-validation (out-of-fold)",
        "oof_metrics": m,
        "oof_headline_per_fold_mean_std": {k: summary[k] for k in config.HEADLINE_METRICS},
        "oof_per_tier": per_tier_mae(y, oof),
        "permutation_importance": imp[["feature", "perm_importance", "perm_weight"]]
        .to_dict(orient="records"),
    }
    write_json(run["report"], report)

    # Compact per-model provenance stored next to the model itself.
    write_json(run["run_info"], {
        "run_version": version,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_file": str(run["model_file"].relative_to(config.PROJECT_ROOT)),
        "output_dir": str(run["output_dir"].relative_to(config.PROJECT_ROOT)),
        "best_model": best_name,
        "best_hyperparameters": best_params,
        "data_source": str(config.MERGED_FILE.relative_to(config.PROJECT_ROOT)),
        "features": config.FEATURES,
        "target": config.TARGET,
        "n_labelled": int(len(X)),
        "cv_headline_metrics": {k: round(m[k], 5) for k in config.HEADLINE_METRICS},
    })
    _append_registry(version, best_name, m)

    if full:
        _full_artifacts(version)

    log(f"Run {version} complete.")
    print(f"Run version:  {version}")
    print(f"Best model:   {best_name}")
    print(f"Model dir:    models/{run['model_dir'].name}")
    print(f"Output dir:   outputs/{run['output_dir'].name}")
    print(f"Registry:     {config.RUNS_INDEX}")
    return version


def _append_registry(version: int, best_name: str, m: dict) -> None:
    """Append this run to the append-only registry outputs/runs_index.csv."""
    row = {
        "version": version,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_dir": f"models/model_{version}",
        "output_dir": f"outputs/output_{version}",
        "best_model": best_name,
        **{k: round(m[k], 5) for k in config.HEADLINE_METRICS},
        "quadratic_kappa": round(m["quadratic_kappa"], 5),
        "data_source": str(config.MERGED_FILE.relative_to(config.PROJECT_ROOT)),
    }
    config.RUNS_INDEX.parent.mkdir(parents=True, exist_ok=True)
    if config.RUNS_INDEX.exists():
        reg = pd.read_csv(config.RUNS_INDEX)
        reg = reg[reg["version"] != version]  # replace if re-run with same version
        reg = pd.concat([reg, pd.DataFrame([row])], ignore_index=True)
    else:
        reg = pd.DataFrame([row])
    reg.sort_values("version").to_csv(config.RUNS_INDEX, index=False)


def _full_artifacts(version: int) -> None:
    """Run evaluate -> score -> visualize so output_<version> is self-complete.

    Imported lazily to keep ``src.train`` importable even if a downstream module
    is being edited, and to avoid any import cycle. All three stages log into the
    already-open training log, so the run keeps a single unified log file.
    """
    from . import evaluate as _eval, score as _score, visualize as _viz
    log(f"--full: completing artifacts for run {version} "
        f"(evaluate -> score -> visualize)...")
    _eval.evaluate(version)                 # in-sample metrics + confusion matrix
    _score.score(version=version)           # genome-wide druggability predictions
    _viz.make_all(version)                  # all figures (needs predictions for fig 08)


def main() -> None:
    p = argparse.ArgumentParser(description="Train the druggability regressor(s)")
    p.add_argument("--version", type=int, default=None,
                   help="Run version (default: next unused). Reuse to overwrite a run.")
    p.add_argument("--model", default=None,
                   help="Train exactly this candidate (e.g. XGBoost) as its own run. "
                        f"Choices: {list(models.candidates())}")
    p.add_argument("--all-models", action="store_true",
                   help="Train EVERY candidate, each as its own versioned run "
                        "(output_2, output_3, ...) for a like-for-like comparison.")
    p.add_argument("--start-version", type=int, default=None,
                   help="First version number for --all-models (default: next unused).")
    p.add_argument("--full", action="store_true",
                   help="Also run evaluate + score + visualize on each run so every "
                        "output_N is self-complete (figures + predictions), not just "
                        "the training artifacts.")
    args = p.parse_args()

    if args.all_models:
        names = [n for n in models.candidates() if n != "Baseline (mean)"]
        v = args.start_version if args.start_version is not None else config.next_version()
        print(f"Training {len(names)} models as separate runs, versions "
              f"{v}..{v + len(names) - 1}")
        for i, name in enumerate(names):
            try:
                train(v + i, model_name=name, full=args.full)
            finally:
                close_log()
        print(f"\nAll {len(names)} model runs complete. Compare: {config.RUNS_INDEX}")
        return

    try:
        train(args.version, model_name=args.model, full=args.full)
    finally:
        close_log()


if __name__ == "__main__":
    main()
