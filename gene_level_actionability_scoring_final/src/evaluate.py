"""Evaluate a trained TDL actionability model on a labelled gene table.

Given any CSV with ``gene`` + ``tdl_label`` (or a raw ``TDL`` string), rebuild the
real features, score with the saved model and report full multiclass metrics.
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from . import config
from .features import build_feature_frame
from .train import multiclass_metrics
from .utils import log, ensure_parent, write_json, start_log, close_log, normalise_symbol


def _coerce_labels(df: pd.DataFrame) -> pd.DataFrame:
    if config.LABEL_COLUMN in df.columns:
        df[config.LABEL_COLUMN] = df[config.LABEL_COLUMN].astype(int)
    elif "TDL" in df.columns:
        df[config.LABEL_COLUMN] = df["TDL"].astype(str).str.strip().map(config.TDL_TO_LABEL)
    else:
        raise ValueError(f"Labelled input needs '{config.LABEL_COLUMN}' or 'TDL' column.")
    return df[df[config.LABEL_COLUMN].notna()]


def evaluate(labelled_data: str, model_path: str, output: str) -> None:
    raw = pd.read_csv(labelled_data)
    raw["gene"] = raw["gene"].map(normalise_symbol)
    raw = _coerce_labels(raw)

    df = build_feature_frame(raw)
    model = joblib.load(model_path)
    prob = model.predict_proba(df[config.NUMERIC_FEATURES])
    y = df[config.LABEL_COLUMN].to_numpy().astype(int)

    metrics = multiclass_metrics(y, prob)
    log(f"Evaluation: acc={metrics['accuracy']:.3f} balAcc={metrics['balanced_accuracy']:.3f} "
        f"macroF1={metrics['macro_f1']:.3f} kappa={metrics['quadratic_kappa']:.3f}")

    ensure_parent(output)
    write_json(output, metrics)
    # Also emit a flat one-row CSV for quick spreadsheet inspection.
    flat = {k: v for k, v in metrics.items() if k != "per_class"}
    pd.DataFrame([flat]).to_csv(str(output).replace(".json", ".csv"), index=False)
    print(f"Saved evaluation metrics: {output}")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate the TDL actionability model")
    p.add_argument("--labelled-data", default=str(config.OUTPUT_ROOT / "merged_training_data.csv"))
    p.add_argument("--model", default=str(config.MODEL_ROOT / "tdl_actionability_model.joblib"))
    p.add_argument("--output", default=str(config.OUTPUT_ROOT / "evaluation_metrics.json"))
    args = p.parse_args()
    start_log("evaluate")
    try:
        evaluate(args.labelled_data, args.model, args.output)
    finally:
        close_log()


if __name__ == "__main__":
    main()
