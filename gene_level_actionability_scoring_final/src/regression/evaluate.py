"""Evaluate the trained druggability regressor on the labelled genes.

Reports continuous-error metrics (MAE/RMSE/R2/Spearman) and ordinal metrics
after rounding to the nearest tier (accuracy, quadratic-weighted kappa,
within-1-tier), plus the per-tier error breakdown and the rounded-tier
confusion matrix. Note: metrics computed by re-scoring the training data are
optimistic — the honest estimates are the out-of-fold numbers from src.train
(outputs/oof_predictions.csv / model_report.json).
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .. import config
from ..data import load_dataset
from ..metrics import regression_metrics, per_tier_mae, to_tier
from ..utils import log, write_json, start_log, close_log


def evaluate(version=None) -> None:
    version = config.resolve_version(version)
    run = config.run_dirs(version)
    log(f"Evaluating run version {version} (models/{run['model_dir'].name})")
    ds = load_dataset()
    model = joblib.load(run["model_file"])
    output = run["eval"]

    pred = model.predict(ds.X)
    y = ds.y
    m = regression_metrics(y, pred)
    cm = confusion_matrix(y, to_tier(pred), labels=[0, 1, 2, 3]).tolist()
    log(f"In-sample: MAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} R2={m['R2']:.3f} "
        f"Spearman={m['Spearman']:.3f} kappa={m['quadratic_kappa']:.3f} "
        f"tierAcc={m['tier_accuracy']:.3f}")
    log("NOTE: these are in-sample; see outputs/oof_predictions.csv for honest OOF.")

    payload = {
        "run_version": version,
        "note": "in-sample fit metrics (optimistic); honest metrics are OOF in model_report.json",
        "n_genes": int(len(y)),
        "metrics": m,
        "per_tier": per_tier_mae(y, pred),
        "confusion_matrix_rounded": cm,
        "confusion_labels": [config.TIER_NAMES[k] for k in range(4)],
    }
    write_json(output, payload)
    pd.DataFrame([m]).to_csv(str(output).replace(".json", ".csv"), index=False)
    print(f"Saved evaluation metrics: {output}")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate the druggability regressor")
    p.add_argument("--version", type=int, default=None, help="Run version (default: latest)")
    args = p.parse_args()
    run = config.run_dirs(config.resolve_version(args.version))
    start_log("evaluate", log_dir=run["log_dir"])
    try:
        evaluate(args.version)
    finally:
        close_log()


if __name__ == "__main__":
    main()
