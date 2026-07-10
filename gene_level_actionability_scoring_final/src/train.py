from __future__ import annotations

import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from lightgbm import LGBMClassifier
except Exception as exc:
    raise ImportError("Install LightGBM with: pip install lightgbm") from exc

from .config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, LABEL_COLUMN
from .utils import validate_columns, ensure_parent, write_json


def build_model() -> Pipeline:
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=3,
        subsample=0.9,
        colsample_bytree=0.9,
        class_weight="balanced",
        random_state=42,
        verbosity=-1,
    )

    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    names = list(NUMERIC_FEATURES)
    onehot = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
    names.extend(onehot.get_feature_names_out(CATEGORICAL_FEATURES).tolist())
    return names


def compute_shap_weights(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    import shap

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(X)
    names = transformed_feature_names(pipeline)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    raw = pd.DataFrame({
        "transformed_feature": names,
        "mean_abs_shap": mean_abs_shap,
    })

    def original_name(name: str) -> str:
        for cat in CATEGORICAL_FEATURES:
            if name.startswith(cat + "_"):
                return cat
        return name

    raw["feature"] = raw["transformed_feature"].map(original_name)

    grouped = (
        raw.groupby("feature", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
    )

    total = grouped["mean_abs_shap"].sum()
    grouped["learned_weight"] = grouped["mean_abs_shap"] / total if total > 0 else 0
    return grouped


def train(training_data: str, model_out: str, weights_out: str, report_out: str) -> None:
    df = pd.read_csv(training_data)
    validate_columns(df, require_label=True)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[LABEL_COLUMN].astype(int)

    if y.nunique() != 2:
        raise ValueError("Training data must contain both actionable and non-actionable genes.")

    pipeline = build_model()
    report = {
        "level": "gene",
        "model": "LightGBM gradient-boosted tree classifier",
        "score_design": "ML probability plus SHAP-derived learned-weight score",
        "n_genes": int(len(df)),
        "n_actionable": int(y.sum()),
        "n_non_actionable": int((1 - y).sum()),
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    }

    if len(df) >= 24 and y.value_counts().min() >= 6:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        pipeline.fit(X_train, y_train)
        prob = pipeline.predict_proba(X_test)[:, 1]
        report["holdout_roc_auc"] = float(roc_auc_score(y_test, prob))
        report["holdout_pr_auc"] = float(average_precision_score(y_test, prob))
    else:
        report["validation_note"] = "Small dataset; external validation recommended."

    pipeline.fit(X, y)

    ensure_parent(model_out)
    joblib.dump(pipeline, model_out)

    weights = compute_shap_weights(pipeline, X)
    ensure_parent(weights_out)
    weights.to_csv(weights_out, index=False)

    write_json(report_out, report)

    print(f"Saved model: {model_out}")
    print(f"Saved learned SHAP weights: {weights_out}")
    print(f"Saved report: {report_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train gene-level actionability model")
    parser.add_argument("--training-data", required=True)
    parser.add_argument("--model-out", default="models/gene_actionability_model.joblib")
    parser.add_argument("--weights-out", default="outputs/learned_feature_weights.csv")
    parser.add_argument("--report-out", default="outputs/model_report.json")
    args = parser.parse_args()
    train(args.training_data, args.model_out, args.weights_out, args.report_out)


if __name__ == "__main__":
    main()
