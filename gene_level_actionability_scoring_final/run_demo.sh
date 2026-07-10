#!/usr/bin/env bash
set -euo pipefail

# End-to-end pipeline. Everything is built from the REAL reference data under
# data/ (see data/mapping_table.md and data/features_we_agree.md):
#
#   label  y in {0,1,2,3}  = TCRD Target Development Level (Tdark..Tclin)
#   features               = conservation (phastCons) + COSMIC CGC fields
#                            + synthetic-lethal partner counts
#
# Outputs land in outputs/ (merged data, model report, metrics, ranked scores,
# figures/, logs/) and models/. Nothing here needs the 7.9 GB TCRD SQL dump —
# the flat Pharos TDL mapping supplies the label.

cd "$(dirname "$0")"

echo "==> 1/4  Train (build merged dataset, cross-validate, fit final model)"
python -m src.train

echo "==> 2/4  Evaluate on the full labelled dataset"
python -m src.evaluate

echo "==> 3/4  Render performance & data figures -> outputs/figures/"
python -m src.visualize

echo "==> 4/4  Score example candidate genes -> outputs/ranked_gene_actionability_scores.csv"
python -m src.score --genes data/examples/example_gene_candidates.csv

echo "==> done. See outputs/model_report.json, outputs/figures/, outputs/logs/"
