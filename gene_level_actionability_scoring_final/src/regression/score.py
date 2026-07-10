"""Predict druggability for genes with the trained regressor.

By default scores **every gene** in data/merged_features.csv (all 34,600,
including the 16,105 that have no TCRD label yet — the most useful output: a
druggability prediction for un-annotated targets) and writes a ranked table.

A custom gene table can be supplied instead; it must contain the feature columns
(or be a slice of merged_features.csv).

Output columns: gene, druggability_rank, druggability_score (0-100), predicted
TDL tier, the raw 0-3 prediction, whether it was in the training set, and the
true tier where known.
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from .. import config
from ..data import load_dataset, _coerce
from ..metrics import to_tier
from ..utils import log, ensure_parent, start_log, close_log


def score(genes_path=None, version=None, output=None) -> None:
    version = config.resolve_version(version)
    run = config.run_dirs(version)
    output = output or run["predictions"]
    log(f"Scoring with run version {version} (models/{run['model_dir'].name})")
    model = joblib.load(run["model_file"])

    if genes_path is None:
        ds = load_dataset()
        df = ds.frame
    else:
        df = _coerce(pd.read_csv(genes_path, dtype=str, keep_default_na=False))
    missing = [c for c in config.FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing feature columns: {missing}")

    pred = model.predict(df[config.FEATURES])
    out = pd.DataFrame({config.ID_COLUMN: df[config.ID_COLUMN]})
    out["druggability_pred"] = np.round(pred, 4)  # raw model output (drives ranking)
    # 0-100 score: clip the raw prediction into the target's valid [0,3] band
    # first, so linear/MLP extrapolation can't yield >100 or <0 scores. Ranking
    # still uses the unclipped prediction, so ties at the extremes keep their order.
    clipped = np.clip(pred, config.TARGET_MIN, config.TARGET_MAX)
    out["druggability_score"] = np.round(clipped / config.TARGET_MAX * 100, 2)
    tier = to_tier(pred)
    out["predicted_tier"] = tier
    out["predicted_TDL"] = [config.TIER_NAMES[k] for k in tier]
    if config.TARGET in df.columns:
        out["in_training_set"] = df[config.TARGET].notna().values
        out["true_tier"] = df[config.TARGET].values
        out["true_TDL"] = [config.TIER_NAMES[int(k)] if pd.notna(k) else "unlabelled"
                           for k in df[config.TARGET].values]

    out = out.sort_values("druggability_pred", ascending=False)
    out["druggability_rank"] = np.arange(1, len(out) + 1)
    front = [config.ID_COLUMN, "druggability_rank", "druggability_score",
             "predicted_TDL", "druggability_pred"]
    out = out[front + [c for c in out.columns if c not in front]]

    ensure_parent(output)
    out.to_csv(output, index=False)
    log(f"Scored {len(out):,} genes. Top 8: "
        + ", ".join(f"{g}({s})" for g, s in zip(out[config.ID_COLUMN].head(8),
                                                out['druggability_score'].head(8))))
    print(f"Saved druggability predictions: {output}")


def main() -> None:
    p = argparse.ArgumentParser(description="Predict gene druggability")
    p.add_argument("--genes", default=None,
                   help="CSV with the feature columns (default: all of merged_features.csv)")
    p.add_argument("--version", type=int, default=None, help="Run version (default: latest)")
    p.add_argument("--output", default=None)
    args = p.parse_args()
    run = config.run_dirs(config.resolve_version(args.version))
    start_log("score", log_dir=run["log_dir"])
    try:
        score(args.genes, args.version, args.output)
    finally:
        close_log()


if __name__ == "__main__":
    main()
