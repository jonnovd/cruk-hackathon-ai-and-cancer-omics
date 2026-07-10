"""Score candidate genes for actionability with the trained TDL model.

Input: a CSV with at least a ``gene`` column (HGNC symbol). Extra columns
(``human_ortholog``, ``species``, ``cancer_type``, ...) are carried through. If no
``gene`` column exists but ``human_ortholog`` does, it is used as the gene key.

Output: the candidates ranked by a continuous actionability score derived from
the predicted TDL-tier probability distribution:

    predicted_tdl            arg-max tier (Tdark..Tclin)
    expected_tier            Σ k·P(tier=k)          (0..3)
    actionability_score      expected_tier scaled to 0..100
    p_druggable              P(Tchem or Tclin)      (small-molecule-tractable)
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import build_feature_frame
from .utils import log, ensure_parent, start_log, close_log, normalise_symbol


def score(genes: str, model_path: str, output: str) -> None:
    raw = pd.read_csv(genes)
    if config.ID_COLUMN not in raw.columns and "human_ortholog" in raw.columns:
        raw[config.ID_COLUMN] = raw["human_ortholog"]
    raw[config.ID_COLUMN] = raw[config.ID_COLUMN].map(normalise_symbol)

    df = build_feature_frame(raw)
    model = joblib.load(model_path)
    prob = model.predict_proba(df[config.NUMERIC_FEATURES])

    tiers = np.arange(config.N_CLASSES)
    exp_tier = (prob * tiers).sum(axis=1)
    out = df.copy()
    for k in range(config.N_CLASSES):
        out[f"prob_{config.LABEL_TO_TDL[k]}"] = np.round(prob[:, k], 4)
    out["predicted_tdl"] = [config.LABEL_TO_TDL[i] for i in prob.argmax(axis=1)]
    out["expected_tier"] = np.round(exp_tier, 3)
    out["actionability_score"] = np.round(exp_tier / (config.N_CLASSES - 1) * 100, 2)
    out["p_druggable"] = np.round(prob[:, 2:].sum(axis=1), 4)
    out["actionability_rank"] = out["actionability_score"].rank(ascending=False, method="dense").astype(int)

    out = out.sort_values("actionability_score", ascending=False)
    front = [config.ID_COLUMN, "actionability_rank", "actionability_score",
             "predicted_tdl", "expected_tier", "p_druggable"]
    ordered = front + [c for c in out.columns if c not in front]
    ensure_parent(output)
    out[ordered].to_csv(output, index=False)
    log(f"Scored {len(out)} genes; top: "
        + ", ".join(f"{g}={s}" for g, s in zip(out[config.ID_COLUMN].head(5),
                                               out['actionability_score'].head(5))))
    print(f"Saved ranked gene scores: {output}")


def main() -> None:
    p = argparse.ArgumentParser(description="Score candidate genes for actionability")
    p.add_argument("--genes", required=True)
    p.add_argument("--model", default=str(config.MODEL_ROOT / "tdl_actionability_model.joblib"))
    p.add_argument("--output", default=str(config.OUTPUT_ROOT / "ranked_gene_actionability_scores.csv"))
    args = p.parse_args()
    start_log("score")
    try:
        score(args.genes, args.model, args.output)
    finally:
        close_log()


if __name__ == "__main__":
    main()
