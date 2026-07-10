"""Frame druggability as 4-class ordinal *classification* and test whether it
beats the regression framing on **macro-F1**.

The regression pipeline (src.train) predicts a continuous 0-3 score and rounds it
to a tier. This module predicts the tier {0,1,2,3} directly with a balanced
classifier zoo, and does a like-for-like comparison:

    best tuned classifier      (native OOF tier prediction)
      vs
    champion regressor         (its OOF prediction, rounded to the nearest tier)

both scored on the SAME labelled genes with the SAME 5-fold stratified OOF, so
the only difference is the learning objective. Macro-F1 is the headline because
the target is ~64% Tbio: it weights all four tiers equally and so rewards
resolving the rare, actionable Tchem/Tclin tiers.

Artifacts (mirrors a regression run):
    models/model_clf/druggability_classifier.joblib
    outputs/output_clf/  oof, per-class F1, confusion, predictions, figures,
                         and classification_vs_regression.{csv,json} (the verdict)

Run (after the regression sweep + compare_runs have chosen a champion):
    python -m src.classify
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score

import optuna

from .. import config, models
from ..data import load_dataset
from ..metrics import classification_metrics
from ..regression.train import _FrozenTrial
from ..utils import log, write_json, start_log, close_log

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# Dedicated (non-numbered) run directory for the classification experiment.
# Profile-aware so the base-30 and enriched (incl. TCRD) classification runs are
# kept side by side for the model-evolution comparison.
_SUFFIX = "" if config.FEATURE_PROFILE == "base" else f"_{config.FEATURE_PROFILE}"
MODEL_DIR = config.MODEL_ROOT / f"model_clf{_SUFFIX}"
OUTPUT_DIR = config.OUTPUT_ROOT / f"output_clf{_SUFFIX}"
FIG_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"
MODEL_FILE = MODEL_DIR / "druggability_classifier.joblib"

# Headline metric for selecting the best classifier + the framing comparison.
PRIMARY = "macro_f1"
TUNE_SCORING = "f1_macro"
TIERS = [config.TIER_NAMES[k] for k in range(4)]


# --------------------------------------------------------------------------- #
# Out-of-fold prediction (class labels)                                        #
# --------------------------------------------------------------------------- #
def oof_predict(pipeline, X, y, cv):
    """Pooled out-of-fold class predictions + per-fold metric dicts."""
    oof = np.zeros(len(X), dtype=int)
    fold_metrics = []
    for tr, te in cv.split(X, y):
        est = clone(pipeline)
        est.fit(X.iloc[tr], y[tr])
        # CatBoost's classifier predict() returns shape (n, 1); ravel so every
        # estimator yields a flat (n,) integer prediction.
        pred = np.ravel(est.predict(X.iloc[te])).astype(int)
        oof[te] = pred
        fold_metrics.append(classification_metrics(y[te], pred))
    return oof, fold_metrics


def compare_models(X, y, cv) -> pd.DataFrame:
    rows = []
    for name, spec in models.classifier_candidates().items():
        oof, fm = oof_predict(spec["pipeline"], X, y, cv)
        m = classification_metrics(y, oof)
        rows.append({
            "model": name,
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "accuracy": m["accuracy"],
            "quadratic_kappa": m["quadratic_kappa"],
            "macro_f1_fold_std": float(np.std([f["macro_f1"] for f in fm])),
            **{f"f1_{TIERS[k]}": m["per_class_f1"][TIERS[k]] for k in range(4)},
        })
        log(f"  {name:<16} macroF1={m['macro_f1']:.4f}±"
            f"{rows[-1]['macro_f1_fold_std']:.4f}  wF1={m['weighted_f1']:.4f}  "
            f"acc={m['accuracy']:.4f}  kappa={m['quadratic_kappa']:.3f}")
    return pd.DataFrame(rows).sort_values(PRIMARY, ascending=False).reset_index(drop=True)


def tune(name, X, y, cv):
    spec = models.classifier_candidates()[name]
    space, base = spec.get("optuna"), spec["pipeline"]
    if space is None:
        return clone(base), {}

    def objective(trial):
        est = clone(base).set_params(**space(trial))
        # n_jobs=1 on the folds; the estimators parallelise internally (see the
        # matching note in src.train.tune) to avoid core oversubscription.
        scores = cross_val_score(est, X, y, scoring=TUNE_SCORING, cv=cv,
                                 n_jobs=1, error_score="raise")
        return -float(np.mean(scores))  # maximise macro-F1

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=config.OPTUNA_TRIALS, show_progress_bar=False)
    best = {k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in study.best_params.items()}
    tuned = clone(base).set_params(**space(_FrozenTrial(study.best_params)))
    log(f"  tuned {name}: best CV macroF1={-study.best_value:.4f} "
        f"over {config.OPTUNA_TRIALS} trials  ·  best params: {best}")
    return tuned, best


# --------------------------------------------------------------------------- #
# Champion regressor's rounded-tier F1 (the baseline to beat)                  #
# --------------------------------------------------------------------------- #
def _champion_regression_f1():
    """Read the champion regression run from the registry, recompute its
    classification metrics by rounding its OOF prediction to the nearest tier."""
    if not config.RUNS_INDEX.exists():
        return None
    reg = pd.read_csv(config.RUNS_INDEX).sort_values("RMSE").reset_index(drop=True)
    champ = reg.iloc[0]
    oof_path = config.PROJECT_ROOT / champ["output_dir"] / "oof_predictions.csv"
    if not oof_path.exists():
        return None
    oof = pd.read_csv(oof_path)
    m = classification_metrics(oof["true_tier"], oof["pred_tier"])
    return {
        "version": int(champ["version"]),
        "model": str(champ["best_model"]),
        "output_dir": str(champ["output_dir"]),
        "RMSE": float(champ["RMSE"]),
        **m,
    }


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
def _figures(oof_true, oof_pred, board, clf_m, reg_m, best_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TIER_COLORS = ["#56B4E9", "#009E73", "#E69F00", "#D55E00"]
    ACCENT, GOLD, GREY = "#0072B2", "#E69F00", "#8C8C8C"
    SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#F7FBFF", "#08519C"])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 11, "savefig.dpi": 160, "savefig.bbox": "tight"})

    # 01 classifier selection (macro-F1)
    b = board.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = [GOLD if mdl == best_name else ACCENT for mdl in b["model"]]
    ax.barh(np.arange(len(b)), b["macro_f1"], color=colors, height=0.66,
            xerr=b["macro_f1_fold_std"], error_kw=dict(ecolor=GREY, lw=1))
    for i, v in enumerate(b["macro_f1"]):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(np.arange(len(b)), b["model"])
    ax.set_xlabel("cross-validated macro-F1 (higher is better)")
    ax.set_title("Classifier selection · 5-fold OOF · gold = best",
                 loc="left", fontweight="bold")
    fig.savefig(FIG_DIR / "01_classifier_selection.png"); plt.close(fig)

    # 02 confusion (row-normalised)
    cm = confusion_matrix(oof_true, oof_pred, labels=[0, 1, 2, 3])
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.8, 5))
    im = ax.imshow(cmn, cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(4), TIERS); ax.set_yticks(range(4), TIERS)
    ax.set_xlabel("predicted tier"); ax.set_ylabel("true tier")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    fontsize=10, color="white" if cmn[i, j] > 0.6 else "#222")
    ax.set_title(f"Classifier confusion (OOF) · {best_name}", loc="left", fontweight="bold")
    ax.grid(False); fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.savefig(FIG_DIR / "02_confusion.png"); plt.close(fig)

    # 03 head-to-head: per-class F1 + macro-F1, classification vs regression
    x = np.arange(4); w = 0.38
    clf_f1 = [clf_m["per_class_f1"][t] for t in TIERS]
    reg_f1 = [reg_m["per_class_f1"][t] for t in TIERS] if reg_m else [0] * 4
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8),
                             gridspec_kw={"width_ratios": [2.3, 1]})
    axes[0].bar(x - w / 2, clf_f1, w, label=f"classification ({best_name})", color=ACCENT)
    axes[0].bar(x + w / 2, reg_f1, w,
                label=f"regression rounded ({reg_m['model'] if reg_m else 'n/a'})", color=GREY)
    axes[0].set_xticks(x, TIERS); axes[0].set_ylabel("F1"); axes[0].legend()
    axes[0].set_title("Per-class F1", loc="left", fontweight="bold")
    macro = [clf_m["macro_f1"], reg_m["macro_f1"] if reg_m else 0]
    bars = axes[1].bar(["classif.", "regress."], macro, color=[ACCENT, GREY], width=0.6)
    for bar, v in zip(bars, macro):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}",
                     ha="center", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("macro-F1")
    axes[1].set_title("Macro-F1 (headline)", loc="left", fontweight="bold")
    fig.suptitle("Classification vs regression framing", x=0.06, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "03_framing_comparison.png"); plt.close(fig)
    log(f"  wrote 3 figures -> {FIG_DIR}")


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def run() -> dict:
    for d in (MODEL_DIR, OUTPUT_DIR, FIG_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    log("=== CLASSIFICATION FRAMING (4-class ordinal, balanced) ===")
    ds = load_dataset()
    X, y = ds.X, ds.y
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)

    log(f"Comparing {len(models.classifier_candidates())} classifiers "
        f"({config.CV_FOLDS}-fold stratified OOF, macro-F1)...")
    board = compare_models(X, y, cv)
    board.to_csv(OUTPUT_DIR / "model_selection.csv", index=False)
    best_name = board.iloc[0]["model"]
    log(f"Best classifier by macro-F1: {best_name} ({board.iloc[0]['macro_f1']:.4f})")

    log(f"Tuning {best_name} with Optuna ({config.OPTUNA_TRIALS} TPE trials, macro-F1)...")
    tuned, best_params = tune(best_name, X, y, cv)

    log("Honest OOF with the tuned classifier...")
    oof_pred, fold_metrics = oof_predict(tuned, X, y, cv)
    clf_m = classification_metrics(y, oof_pred)
    log(f"OOF  macroF1={clf_m['macro_f1']:.4f}  wF1={clf_m['weighted_f1']:.4f}  "
        f"acc={clf_m['accuracy']:.4f}  kappa={clf_m['quadratic_kappa']:.3f}")
    log("  per-class F1: " + ", ".join(f"{t}={clf_m['per_class_f1'][t]:.3f}" for t in TIERS))

    # OOF table
    pd.DataFrame({
        "gene": ds.genes.values, "true_tier": y,
        "true_TDL": [config.TIER_NAMES[k] for k in y],
        "pred_tier": oof_pred,
        "pred_TDL": [config.TIER_NAMES[k] for k in oof_pred],
        "correct": (y == oof_pred).astype(int),
    }).to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)

    # Refit production classifier on all labelled genes.
    log("Refitting tuned classifier on all labelled genes...")
    final = clone(tuned).fit(X, y)
    joblib.dump(final, MODEL_FILE)

    # Genome-wide predictions: class + probabilities + expected tier (0-3) score.
    proba = final.predict_proba(ds.frame[config.FEATURES])
    classes = list(final.classes_)
    P = np.zeros((len(ds.frame), 4))
    for j, c in enumerate(classes):
        P[:, int(c)] = proba[:, j]
    exp_tier = P @ np.arange(4)          # expected tier E[k] in [0,3]
    pred_class = P.argmax(axis=1)
    out = pd.DataFrame({config.ID_COLUMN: ds.frame[config.ID_COLUMN].values})
    out["druggability_pred"] = np.round(exp_tier, 4)         # ranking score
    out["druggability_score"] = np.round(exp_tier / config.TARGET_MAX * 100, 2)
    out["predicted_tier"] = pred_class
    out["predicted_TDL"] = [config.TIER_NAMES[int(k)] for k in pred_class]
    for k in range(4):
        out[f"P_{TIERS[k]}"] = np.round(P[:, k], 4)
    if config.TARGET in ds.frame.columns:
        tv = pd.to_numeric(ds.frame[config.TARGET], errors="coerce")
        out["in_training_set"] = tv.notna().values
        out["true_TDL"] = [config.TIER_NAMES[int(k)] if pd.notna(k) else "unlabelled" for k in tv]
    out = out.sort_values("druggability_pred", ascending=False)
    out.insert(1, "druggability_rank", np.arange(1, len(out) + 1))
    out.to_csv(OUTPUT_DIR / "druggability_predictions.csv", index=False)

    # Head-to-head vs champion regressor.
    reg_m = _champion_regression_f1()
    verdict = ("classification" if reg_m is None or clf_m["macro_f1"] > reg_m["macro_f1"]
               else "regression")
    if reg_m:
        log(f"Champion regressor v{reg_m['version']} ({reg_m['model']}): "
            f"rounded macroF1={reg_m['macro_f1']:.4f} (vs classifier {clf_m['macro_f1']:.4f})")
        log(f"VERDICT: {'classification WINS' if verdict == 'classification' else 'regression WINS'} "
            f"on macro-F1 (Δ={clf_m['macro_f1'] - reg_m['macro_f1']:+.4f})")

    comparison = {
        "headline_metric": "macro_f1",
        "classification": {"model": best_name, "best_hyperparameters": best_params, **clf_m},
        "regression_rounded": reg_m,
        "winner": verdict,
        "macro_f1_delta_classification_minus_regression":
            (clf_m["macro_f1"] - reg_m["macro_f1"]) if reg_m else None,
    }
    write_json(OUTPUT_DIR / "classification_vs_regression.json", comparison)
    cmp_rows = [{"framing": "classification", "model": best_name, **{k: clf_m[k] for k in
                 ["macro_f1", "weighted_f1", "accuracy", "quadratic_kappa"]}}]
    if reg_m:
        cmp_rows.append({"framing": "regression (rounded)", "model": reg_m["model"],
                         **{k: reg_m[k] for k in ["macro_f1", "weighted_f1", "accuracy",
                                                  "quadratic_kappa"]}})
    pd.DataFrame(cmp_rows).to_csv(OUTPUT_DIR / "classification_vs_regression.csv", index=False)

    write_json(OUTPUT_DIR / "model_report.json", {
        "task": "Predict gene druggability (TCRD TDL 0-3) as 4-class CLASSIFICATION",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_dir": "models/model_clf", "output_dir": "outputs/output_clf",
        "data_source": str(config.MERGED_FILE.relative_to(config.PROJECT_ROOT)),
        "features": config.FEATURES, "target": config.TARGET,
        "n_labelled": int(len(X)), "n_unlabelled": int(len(ds.unlabelled)),
        "label_distribution": {config.TIER_NAMES[k]: int((y == k).sum()) for k in range(4)},
        "class_weighting": "balanced (all classifiers)",
        "validation": f"{config.CV_FOLDS}-fold stratified cross-validation (out-of-fold)",
        "best_model": best_name, "best_hyperparameters": best_params,
        "model_selection": board.to_dict(orient="records"),
        "oof_metrics": clf_m,
        "comparison_vs_regression": comparison,
    })

    _figures(y, oof_pred, board, clf_m, reg_m, best_name)
    log(f"Classification run complete -> {OUTPUT_DIR}")
    print(f"\nBest classifier:  {best_name}  macro-F1={clf_m['macro_f1']:.4f}")
    if reg_m:
        print(f"Regression rounded ({reg_m['model']}):  macro-F1={reg_m['macro_f1']:.4f}")
        print(f"WINNER on macro-F1:  {verdict.upper()} "
              f"(Δ={clf_m['macro_f1'] - reg_m['macro_f1']:+.4f})")
    return comparison


def main() -> None:
    argparse.ArgumentParser(description="Classification framing + F1 comparison").parse_args()
    start_log("classify", log_dir=LOG_DIR)
    try:
        run()
    finally:
        close_log()


if __name__ == "__main__":
    main()
