"""Train the gene-level TDL actionability classifier.

Model: LightGBM multiclass gradient-boosted trees over the agreed real features,
predicting the TCRD Target Development Level tier (0=Tdark ... 3=Tclin).

Honest performance is measured with **stratified K-fold out-of-fold (OOF)
predictions** — every gene is scored by a model that never saw it — and the
final production model is then refit on all data. Artifacts written:

    models/tdl_actionability_model.joblib   fitted sklearn Pipeline
    outputs/model_report.json               metrics + provenance + config
    outputs/learned_feature_weights.csv     gain + SHAP feature importance
    outputs/oof_predictions.csv             per-gene OOF probs/preds (for plots)
    outputs/cv_fold_metrics.csv             per-fold metrics (stability plots)
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support,
    cohen_kappa_score, roc_auc_score, log_loss, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

try:
    from lightgbm import LGBMClassifier
except Exception as exc:  # pragma: no cover
    raise ImportError("Install LightGBM with: pip install lightgbm") from exc

from . import config
from .dataset import build_dataset
from .utils import log, ensure_parent, write_json, start_log, close_log


# --------------------------------------------------------------------------- #
# Model                                                                        #
# --------------------------------------------------------------------------- #
def build_model() -> Pipeline:
    """Median-impute (only conservation is ever missing) then LightGBM."""
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", LGBMClassifier(**config.LGBM_PARAMS)),
    ])
    pipe.set_output(transform="pandas")  # keep feature names through the imputer
    return pipe


# --------------------------------------------------------------------------- #
# Metrics                                                                       #
# --------------------------------------------------------------------------- #
def multiclass_metrics(y_true, y_prob) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(config.N_CLASSES))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "quadratic_kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        "log_loss": log_loss(y_true, y_prob, labels=labels),
    }
    try:
        m["roc_auc_ovr_macro"] = roc_auc_score(
            y_true, y_prob, multi_class="ovr", average="macro", labels=labels
        )
    except ValueError:
        m["roc_auc_ovr_macro"] = float("nan")
    m["per_class"] = {
        config.LABEL_TO_TDL[k]: {
            "precision": float(prec[k]), "recall": float(rec[k]),
            "f1": float(f1[k]), "support": int(sup[k]),
        } for k in labels
    }
    return m


# --------------------------------------------------------------------------- #
# Cross-validation (out-of-fold predictions)                                   #
# --------------------------------------------------------------------------- #
def cross_validate(X: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.zeros((len(X), config.N_CLASSES), dtype=float)
    fold_metrics = []
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        pipe = build_model()
        pipe.fit(X.iloc[tr], y[tr])
        prob = pipe.predict_proba(X.iloc[te])
        oof[te] = prob
        fm = multiclass_metrics(y[te], prob)
        fm_flat = {k: v for k, v in fm.items() if k != "per_class"}
        fm_flat["fold"] = fold
        fold_metrics.append(fm_flat)
        log(f"  fold {fold}: acc={fm['accuracy']:.3f} macroF1={fm['macro_f1']:.3f} "
            f"kappa={fm['quadratic_kappa']:.3f} auc={fm['roc_auc_ovr_macro']:.3f}")
    return oof, fold_metrics


# --------------------------------------------------------------------------- #
# Feature importance (gain + SHAP)                                             #
# --------------------------------------------------------------------------- #
def feature_importance(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    model = pipe.named_steps["model"]
    gain = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                     index=config.NUMERIC_FEATURES)

    shap_imp = pd.Series(0.0, index=config.NUMERIC_FEATURES)
    try:
        import shap
        Xi = pipe.named_steps["imputer"].transform(X)
        sv = shap.TreeExplainer(model).shap_values(Xi)
        arr = np.asarray(sv)
        # multiclass -> (classes, n, feat) or (n, feat, classes); reduce to per-feature.
        if isinstance(sv, list):
            arr = np.mean([np.abs(s) for s in sv], axis=0)  # (n, feat)
        elif arr.ndim == 3:
            arr = np.abs(arr).mean(axis=2) if arr.shape[2] == config.N_CLASSES else np.abs(arr).mean(axis=0)
        shap_imp = pd.Series(np.abs(arr).mean(axis=0), index=config.NUMERIC_FEATURES)
    except Exception as exc:  # SHAP is best-effort
        log(f"SHAP importance skipped: {exc}")

    imp = pd.DataFrame({
        "feature": config.NUMERIC_FEATURES,
        "gain_importance": gain.values,
        "mean_abs_shap": shap_imp.values,
    })
    imp["gain_weight"] = imp["gain_importance"] / imp["gain_importance"].sum() if imp["gain_importance"].sum() else 0.0
    imp["shap_weight"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum() if imp["mean_abs_shap"].sum() else 0.0
    imp["source"] = imp["feature"].map(lambda f: config.FEATURE_PROVENANCE[f][0])
    imp["agreed_feature"] = imp["feature"].map(lambda f: config.FEATURE_PROVENANCE[f][1])
    return imp.sort_values("gain_weight", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def train(dataset_out: str, model_out: str, report_out: str, weights_out: str,
          oof_out: str, cv_out: str) -> None:
    df = build_dataset()
    ensure_parent(dataset_out)
    df.to_csv(dataset_out, index=False)
    log(f"Saved merged training dataset: {dataset_out}")

    X = df[config.NUMERIC_FEATURES]
    y = df[config.LABEL_COLUMN].to_numpy().astype(int)

    log(f"Cross-validating ({config.CV_FOLDS}-fold stratified)...")
    oof, fold_metrics = cross_validate(X, y)
    cv = multiclass_metrics(y, oof)
    log(f"OOF: acc={cv['accuracy']:.3f} balAcc={cv['balanced_accuracy']:.3f} "
        f"macroF1={cv['macro_f1']:.3f} kappa={cv['quadratic_kappa']:.3f} "
        f"auc(OvR)={cv['roc_auc_ovr_macro']:.3f}")

    # Persist OOF predictions (for plots) with derived actionability score.
    y_pred = oof.argmax(axis=1)
    exp_tier = (oof * np.arange(config.N_CLASSES)).sum(axis=1)
    oof_df = pd.DataFrame({
        "gene": df["gene"], "tdl_label": y, "predicted_label": y_pred,
        **{f"prob_{config.LABEL_TO_TDL[k]}": oof[:, k] for k in range(config.N_CLASSES)},
        "expected_tier": exp_tier,
        "actionability_score": (exp_tier / (config.N_CLASSES - 1) * 100).round(2),
        "p_druggable": oof[:, 2:].sum(axis=1).round(4),  # P(Tchem or Tclin)
    })
    ensure_parent(oof_out)
    oof_df.to_csv(oof_out, index=False)
    pd.DataFrame(fold_metrics).to_csv(cv_out, index=False)

    # Final production model on all data.
    log("Fitting final model on all data...")
    pipe = build_model()
    pipe.fit(X, y)
    ensure_parent(model_out)
    joblib.dump(pipe, model_out)

    imp = feature_importance(pipe, X)
    imp.to_csv(weights_out, index=False)
    log("Feature importance (gain):\n" + imp[["feature", "gain_weight", "shap_weight"]].to_string(index=False))

    report = {
        "task": "Gene-level actionability = TCRD Target Development Level (TDL) tier",
        "model": "LightGBM multiclass gradient-boosted trees",
        "classes": {str(k): config.LABEL_NAMES[k] for k in range(config.N_CLASSES)},
        "label_source": "TCRD / Pharos (PharosTCRD_UniProt_Mapping) — independent of the features",
        "feature_provenance": {f: config.FEATURE_PROVENANCE[f][0] for f in config.NUMERIC_FEATURES},
        "n_genes": int(len(df)),
        "label_distribution": {config.LABEL_TO_TDL[k]: int(v)
                               for k, v in df[config.LABEL_COLUMN].value_counts().sort_index().items()},
        "cv_folds": config.CV_FOLDS,
        "oof_metrics": {k: v for k, v in cv.items() if k != "per_class"},
        "oof_per_class": cv["per_class"],
        "oof_confusion_matrix": confusion_matrix(y, y_pred, labels=list(range(config.N_CLASSES))).tolist(),
        "features": config.NUMERIC_FEATURES,
        "hyperparameters": {k: v for k, v in config.LGBM_PARAMS.items()},
    }
    write_json(report_out, report)

    print(f"Saved model:   {model_out}")
    print(f"Saved report:  {report_out}")
    print(f"Saved weights: {weights_out}")
    print(f"Saved OOF preds: {oof_out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train gene-level TDL actionability model")
    p.add_argument("--dataset-out", default=str(config.OUTPUT_ROOT / "merged_training_data.csv"))
    p.add_argument("--model-out", default=str(config.MODEL_ROOT / "tdl_actionability_model.joblib"))
    p.add_argument("--report-out", default=str(config.OUTPUT_ROOT / "model_report.json"))
    p.add_argument("--weights-out", default=str(config.OUTPUT_ROOT / "learned_feature_weights.csv"))
    p.add_argument("--oof-out", default=str(config.OUTPUT_ROOT / "oof_predictions.csv"))
    p.add_argument("--cv-out", default=str(config.OUTPUT_ROOT / "cv_fold_metrics.csv"))
    args = p.parse_args()

    start_log("train")
    try:
        train(args.dataset_out, args.model_out, args.report_out,
              args.weights_out, args.oof_out, args.cv_out)
    finally:
        close_log()


if __name__ == "__main__":
    main()
