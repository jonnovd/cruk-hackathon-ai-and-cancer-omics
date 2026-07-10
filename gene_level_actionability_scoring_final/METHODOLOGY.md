# Methodology

The unit of prediction is a gene.

1. Train LightGBM on labelled genes.
2. Predict P(actionable | gene evidence).
3. Convert probability to `ml_actionability_score`.
4. Compute SHAP values on the trained model.
5. Aggregate mean absolute SHAP values per original feature.
6. Normalize them into learned weights.
7. Use the learned weights to calculate a transparent weighted evidence score.
8. Rank genes by `final_actionability_score`.

The weights are learned from model behaviour; they are not hand-set.
