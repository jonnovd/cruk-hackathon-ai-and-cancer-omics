#!/usr/bin/env bash
set -euo pipefail

# End-to-end druggability pipeline, entirely on REAL data.
#
#   0. merge_features  build data/merged_features.csv (+ merging_log.log) from the
#                      real sources (gnomad, phastCons, dnds, enhancers, synthetic
#                      lethality) and the TCRD TDL target. See data/features_we_agree 1.md.
#   1. train           compare 7 models with 5-fold stratified cross-validation,
#                      tune the winner, save the best regressor + all metrics.
#   2. evaluate        in-sample metrics (honest metrics are the OOF ones from train).
#   3. visualize       high-quality performance figures -> outputs/figures/.
#   4. score           predict druggability (0-3) for every gene.

cd "$(dirname "$0")"

echo "==> 0/4  Build merged feature table from real data"
python -m src.merge_features

echo "==> 1/4  Train + cross-validate + select best model"
python -m src.train

echo "==> 2/4  Evaluate"
python -m src.evaluate

echo "==> 3/4  Render figures -> outputs/figures/"
python -m src.visualize

echo "==> 4/4  Score every gene -> outputs/druggability_predictions.csv"
python -m src.score

echo "==> done. Headline CV metrics: outputs/cross_validation_metrics.{csv,json}"
echo "         Full report: outputs/model_report.json  ·  figures: outputs/figures/"
