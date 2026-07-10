# Methodology

The unit of prediction is a **gene** (HGNC symbol). The task is **regression**:
predict the TCRD Target Development Level as a continuous value 0–3
(Tdark=0, Tbio=1, Tchem=2, Tclin=3).

## Data

Single source of truth: `data/merged_features.csv` (built by `src.merge_features`;
provenance in `data/merging_log.log`). Six real features
(`pLI`, `Conservation`, `dnds_ratios`, `ActivityLinking_EnhancerNumber`,
`oe_lof_upper`, `partner_count`) + the target `TDL_target`. COSMIC census fields
were excluded for sparsity. Features and target come from independent sources, so
the model is not circular. Training uses the 18,495 genes that carry a target;
the 16,105 unlabelled genes are used only for prediction.

## Preprocessing

Median imputation with a missing-indicator column (features are 87–100% complete
among labelled genes; `partner_count` is dense). Linear models are additionally
standardised. All preprocessing lives inside the sklearn `Pipeline` so nothing
leaks across cross-validation folds.

## Model selection (best model)

`src.train` compares seven candidates — a predict-the-mean baseline, Ridge,
ElasticNet, RandomForest, ExtraTrees, HistGradientBoosting and LightGBM — using
**5-fold stratified out-of-fold (OOF) cross-validation**: every gene is scored by
a model that never trained on it. The winner is randomised-search-tuned (40
configs, same CV), then refit on all labelled genes for production.

**Selection metric = RMSE, not MAE.** The target is ~64% Tbio, so MAE is minimised
by predicting the constant mean; RMSE (and Spearman/quadratic-κ) reward a model
that actually resolves the minority tiers. Tuning and permutation importance use
the same RMSE-aligned scoring.

## Metrics (reported from cross-validation)

Continuous: **MAE, RMSE, R², Spearman ρ**. Ordinal (after rounding the prediction
to the nearest tier): accuracy, quadratic-weighted Cohen's κ, within-1-tier
accuracy, and per-tier MAE. All are written per-fold and pooled to
`outputs/cross_validation_metrics.{csv,json}` and `outputs/model_report.json`.

## Feature importance

Model-agnostic **permutation importance** (rise in RMSE when a feature is shuffled,
20 repeats) on the fitted pipeline, plus native tree importance where available.

## Druggability score

The regressor emits a continuous 0–3 value = the predicted druggability. `src.score`
also reports it as 0–100 and as the rounded TDL tier, and ranks all genes.

## Reproducibility & versioned runs

Fixed `random_state=42` for models, CV splitter and the hyper-parameter search.

Every training run is **versioned**: run `N` writes its model to `models/model_N/`
(with a self-contained `run_info.json`) and all artifacts to `outputs/output_N/`
(report, CV metrics, OOF predictions, figures, timestamped logs). The two share
the number `N`, and `outputs/runs_index.csv` is an append-only registry of every
run (timestamp, best model, MAE/RMSE/R²/Spearman, paths) — so any model is fully
traceable to the exact metrics, hyper-parameters and outputs it produced.
