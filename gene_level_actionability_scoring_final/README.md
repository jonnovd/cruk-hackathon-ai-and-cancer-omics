# Gene-Level Comparative Oncology Actionability Scoring System

Final gene-level version. There is **no variant column**.

The model trains a LightGBM classifier on labelled genes, derives SHAP-based learned feature weights, and outputs gene-level actionability scores and ranks.

## Scores

- `ml_actionability_score`: direct model probability × 100
- `learned_weight_actionability_score`: transparent score using SHAP-derived learned weights
- `final_actionability_score`: average of the two

## Train

```bash
python -m src.train --training-data data/example_gene_training_data.csv --model-out models/gene_actionability_model.joblib --weights-out outputs/learned_feature_weights.csv --report-out outputs/model_report.json
```

## Score

```bash
python -m src.score --genes data/example_gene_candidates.csv --model models/gene_actionability_model.joblib --weights outputs/learned_feature_weights.csv --output outputs/ranked_gene_actionability_scores.csv
```

## Evaluate

```bash
python -m src.evaluate --labelled-data data/example_gene_training_data.csv --model models/gene_actionability_model.joblib --output outputs/evaluation_metrics.csv
```
