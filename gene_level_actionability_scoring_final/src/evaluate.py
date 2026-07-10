from __future__ import annotations

import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)

from .config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, LABEL_COLUMN
from .utils import validate_columns, ensure_parent


def evaluate_classifier(y_true, y_prob, threshold: float = 0.5) -> pd.Series:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return pd.Series({
        "N_genes": len(y_true),
        "N_actionable": int(y_true.sum()),
        "N_non_actionable": int(len(y_true) - y_true.sum()),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    })


def evaluate(labelled_data: str, model_path: str, output: str, threshold: float = 0.5) -> None:
    df = pd.read_csv(labelled_data)
    validate_columns(df, require_label=True)

    model = joblib.load(model_path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[LABEL_COLUMN].astype(int)

    prob = model.predict_proba(X)[:, 1]
    metrics = evaluate_classifier(y, prob, threshold=threshold)

    ensure_parent(output)
    metrics.to_frame().T.to_csv(output, index=False)
    print(f"Saved evaluation metrics: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate gene-level classifier")
    parser.add_argument("--labelled-data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="outputs/evaluation_metrics.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    evaluate(args.labelled_data, args.model, args.output, args.threshold)


if __name__ == "__main__":
    main()
