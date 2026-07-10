"""Configuration for the gene-level druggability *regression* pipeline.

The model predicts a gene's **druggability** as a continuous score on the TCRD
Target Development Level scale (0=Tdark ... 3=Tclin) — treated as REGRESSION, not
classification — from the merged real-data feature table:

    data/merged_features.csv   (built by src.merge_features)

Features (COSMIC deliberately excluded — too sparse):
    pLI, Conservation, dnds_ratios, ActivityLinking_EnhancerNumber,
    oe_lof_upper, partner_count
Target:
    TDL_target  in {0,1,2,3}  ('N/A' for unlabelled genes)

Everything downstream is data-driven from this file; see data/merging_log.log
for the provenance of every column.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MODEL_ROOT = PROJECT_ROOT / "models"

MERGED_FILE = DATA_ROOT / "merged_features.csv"

# The four headline metrics the report leads with.
HEADLINE_METRICS = ["MAE", "RMSE", "R2", "Spearman"]

# --------------------------------------------------------------------------- #
# Versioned, traceable runs                                                    #
# --------------------------------------------------------------------------- #
# Every training run N writes its model to  models/model_N/  and all of its
# artifacts (report, CV metrics, OOF, figures, logs, ...) to  outputs/output_N/ .
# The two share the version number N so a model always maps to its outputs.
# outputs/runs_index.csv is the append-only registry of every run.
RUNS_INDEX = OUTPUT_ROOT / "runs_index.csv"


def run_dirs(version: int) -> dict:
    """All file paths for run ``version`` (model_<N> / output_<N>)."""
    out = OUTPUT_ROOT / f"output_{version}"
    mdl = MODEL_ROOT / f"model_{version}"
    return {
        "version": version,
        "output_dir": out,
        "model_dir": mdl,
        "model_file": mdl / "druggability_regressor.joblib",
        "run_info": mdl / "run_info.json",
        "report": out / "model_report.json",
        "model_selection": out / "model_selection.csv",
        "oof": out / "oof_predictions.csv",
        "importance": out / "feature_importance.csv",
        "predictions": out / "druggability_predictions.csv",
        "eval": out / "evaluation_metrics.json",
        "cv_csv": out / "cross_validation_metrics.csv",
        "cv_json": out / "cross_validation_metrics.json",
        "figure_dir": out / "figures",
        "log_dir": out / "logs",
    }


def existing_versions() -> list[int]:
    vs = []
    for p in OUTPUT_ROOT.glob("output_*"):
        try:
            vs.append(int(p.name.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return sorted(vs)


def latest_version() -> int | None:
    vs = existing_versions()
    return vs[-1] if vs else None


def next_version() -> int:
    return (latest_version() or 0) + 1


def resolve_version(version: int | None) -> int:
    """Version to read from: the given one, else the latest that exists."""
    if version is not None:
        return version
    v = latest_version()
    if v is None:
        raise FileNotFoundError(
            "No trained run found under outputs/. Train one first: python -m src.train")
    return v

# --------------------------------------------------------------------------- #
# Schema                                                                        #
# --------------------------------------------------------------------------- #
ID_COLUMN = "gene"
TARGET = "TDL_target"

# The 6 model features from merged_features.csv (order is fixed for the model).
FEATURES = [
    "pLI",
    "Conservation",
    "dnds_ratios",
    "ActivityLinking_EnhancerNumber",
    "oe_lof_upper",
    "partner_count",
]

# partner_count is dense (0-filled by the merge); the rest are sparse -> imputed.
DENSE_FEATURES = ["partner_count"]
SPARSE_FEATURES = [f for f in FEATURES if f not in DENSE_FEATURES]

# Ordinal tier meaning of the target / rounded prediction.
TIER_NAMES = {0: "Tdark", 1: "Tbio", 2: "Tchem", 3: "Tclin"}
TIER_LONG = {
    0: "Tdark (understudied)",
    1: "Tbio (biology known)",
    2: "Tchem (small-molecule)",
    3: "Tclin (approved drug)",
}
TARGET_MIN, TARGET_MAX = 0, 3

# --------------------------------------------------------------------------- #
# Model selection                                                              #
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
CV_FOLDS = 5
# Number of random hyper-parameter samples for the winning model's tuning.
TUNE_ITER = 40
# Primary metric for choosing the best model (lower is better). RMSE — not MAE —
# because the target is ~64% Tbio, so MAE is minimised by a constant predictor;
# RMSE (and kappa/Spearman) reward actually resolving the minority tiers.
PRIMARY_METRIC = "RMSE"
# sklearn scoring string aligned with PRIMARY_METRIC (used for tuning + importance).
TUNE_SCORING = "neg_root_mean_squared_error"
