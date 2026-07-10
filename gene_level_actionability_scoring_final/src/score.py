from __future__ import annotations

import argparse
import joblib
import numpy as np
import pandas as pd

from .config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ID_COLUMNS
from .utils import validate_columns, ensure_parent, fixed_0_1


def normalise_feature_for_score(feature: str, values: pd.Series) -> pd.Series:
    if feature == "oncokb_level_numeric":
        return fixed_0_1(values, max_value=4.0)
    if feature in NUMERIC_FEATURES:
        return fixed_0_1(values, max_value=1.0)
    return pd.Series(np.zeros(len(values)), index=values.index)


def learned_weight_score(df: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    score = pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    usable = weights[weights["feature"].isin(NUMERIC_FEATURES)].copy()

    # Categorical SHAP weights are useful for interpretation, but the transparent
    # weighted score uses numeric evidence features only.
    total = usable["learned_weight"].sum()
    if total > 0:
        usable["learned_weight"] = usable["learned_weight"] / total

    for _, row in usable.iterrows():
        feature = row["feature"]
        score += row["learned_weight"] * normalise_feature_for_score(feature, df[feature])

    return (score * 100).round(2)


def top_numeric_contributors(df: pd.DataFrame, weights: pd.DataFrame, top_n: int = 3) -> list[str]:
    usable = weights[weights["feature"].isin(NUMERIC_FEATURES)].copy()
    total = usable["learned_weight"].sum()
    if total > 0:
        usable["learned_weight"] = usable["learned_weight"] / total

    contributors = []
    for _, row in df.iterrows():
        parts = []
        for _, wrow in usable.iterrows():
            feature = wrow["feature"]
            value = normalise_feature_for_score(feature, pd.Series([row[feature]])).iloc[0]
            contribution = wrow["learned_weight"] * value * 100
            parts.append((feature, contribution))
        parts = sorted(parts, key=lambda x: x[1], reverse=True)[:top_n]
        contributors.append("; ".join([f"{name}={value:.2f}" for name, value in parts]))
    return contributors


def score(genes: str, model_path: str, weights_path: str, output: str) -> None:
    df = pd.read_csv(genes)
    validate_columns(df, require_label=False)

    model = joblib.load(model_path)
    weights = pd.read_csv(weights_path)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    probability = model.predict_proba(X)[:, 1]

    out = df.copy()
    out["ml_actionability_probability"] = np.round(probability, 4)
    out["ml_actionability_score"] = np.round(probability * 100, 2)
    out["learned_weight_actionability_score"] = learned_weight_score(df, weights)

    out["final_actionability_score"] = (
        0.5 * out["ml_actionability_score"]
        + 0.5 * out["learned_weight_actionability_score"]
    ).round(2)

    out["actionability_rank"] = out["final_actionability_score"].rank(
        ascending=False, method="dense"
    ).astype(int)

    out["top_learned_weight_contributors"] = top_numeric_contributors(df, weights)

    out = out.sort_values("final_actionability_score", ascending=False)

    front = [c for c in ID_COLUMNS if c in out.columns]
    score_cols = [
        "final_actionability_score",
        "actionability_rank",
        "ml_actionability_score",
        "ml_actionability_probability",
        "learned_weight_actionability_score",
        "top_learned_weight_contributors",
    ]

    ordered = front + score_cols + [c for c in out.columns if c not in front + score_cols]

    ensure_parent(output)
    out[ordered].to_csv(output, index=False)
    print(f"Saved ranked gene scores: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score gene-level actionability")
    parser.add_argument("--genes", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="outputs/ranked_gene_actionability_scores.csv")
    args = parser.parse_args()
    score(args.genes, args.model, args.weights, args.output)


if __name__ == "__main__":
    main()
