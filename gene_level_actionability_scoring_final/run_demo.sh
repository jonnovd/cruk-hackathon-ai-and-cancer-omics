#!/usr/bin/env bash
set -euo pipefail

# End-to-end druggability pipeline, entirely on REAL data.
#
# Shared stages live at src/ top level; the two task framings live in
# src/regression/ and src/classification/.
#
#   0. merge_features         build data/merged_features.csv (+ merging_log.log) from the
#                             real sources (gnomAD constraint, phastCons, dnds, enhancers,
#                             synthetic lethality, protein-domain families, COSMIC census)
#                             and the TCRD TDL target — 30 features.
#   1. regression.train       evaluate the model zoo (Ridge/ElasticNet/RF/ExtraTrees/
#                             HistGBM/LightGBM/XGBoost/CatBoost/MLP/Stacking) with 5-fold
#                             stratified CV, Optuna-tune the winner, save it + all metrics.
#                             --full also runs evaluate + score + visualize for this run.
#   2. regression.evaluate    in-sample metrics (honest metrics are the OOF ones from train).
#   3. regression.visualize   high-quality performance figures -> outputs/output_N/figures/.
#   4. regression.score       predict druggability (0-3) for every gene.
#   5. classification.classify 4-class framing + macro-F1 comparison vs the regression champion.
#
# For the full traceable per-model comparison (each model in its own output_N):
#   python -m src.regression.train --all-models --full   # output_2, output_3, ...
#   python -m src.regression.compare_runs --evaluate      # leaderboard + champion artifacts
#   python -m src.classification.classify                 # classification vs regression (F1)

cd "$(dirname "$0")"

echo "==> 0/5  Build merged feature table from real data"
python -m src.merge_features

echo "==> 1/5  Train zoo + cross-validate + Optuna-tune the best model"
python -m src.regression.train

echo "==> 2/5  Evaluate"
python -m src.regression.evaluate

echo "==> 3/5  Render figures -> outputs/output_N/figures/"
python -m src.regression.visualize

echo "==> 4/5  Score every gene -> druggability_predictions.csv"
python -m src.regression.score

echo "==> 5/5  Classification framing + macro-F1 comparison vs regression"
python -m src.classification.classify

echo "==> done. Headline CV metrics: outputs/output_N/cross_validation_metrics.{csv,json}"
echo "         Full report: outputs/output_N/model_report.json  ·  figures in figures/"
echo "         Framing verdict: outputs/output_clf/classification_vs_regression.json"
