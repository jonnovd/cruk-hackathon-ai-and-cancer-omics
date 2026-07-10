#!/usr/bin/env bash
set -e

python -m src.train \
  --training-data data/example_gene_training_data.csv \
  --model-out models/gene_actionability_model.joblib \
  --weights-out outputs/learned_feature_weights.csv \
  --report-out outputs/model_report.json

python -m src.score \
  --genes data/example_gene_candidates.csv \
  --model models/gene_actionability_model.joblib \
  --weights outputs/learned_feature_weights.csv \
  --output outputs/ranked_gene_actionability_scores.csv

python -m src.evaluate \
  --labelled-data data/example_gene_training_data.csv \
  --model models/gene_actionability_model.joblib \
  --output outputs/evaluation_metrics.csv
