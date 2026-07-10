# Methodology

The unit of prediction is a **gene** (HGNC symbol).

## Target

`tdl_label ∈ {0,1,2,3}` = TCRD Target Development Level (Tdark, Tbio, Tchem,
Tclin). Sourced from the flat Pharos/TCRD `UniProt → TDL` mapping enriched with
gene names. The curated `+` boosts collapse onto their base tier and `Tgray → 0`.
Where a gene maps to several targets, the most developed tier wins.

## Features (agreed set + one real extra)

All features are placed on a common 0–1 scale (`data/features_we_agree.md`):

- `conservation_score` — mean phastCons100way over the gene (already 0–1), direct
  gene-symbol join.
- COSMIC Cancer Gene Census: `cosmic_cgc_flag`, `cgc_tier_score` (Tier1→1, Tier2→0.5),
  `is_oncogene`, `is_tsg`, `is_fusion` (from ROLE_IN_CANCER), `has_translocation_partner`
  (TRANSLOCATION_PARTNER non-empty), `somatic_flag` (SOMATIC=y), `n_tumour_types_score`
  (log-normalised count of somatic tumour types).
- `synthetic_lethal_score` — log-normalised count of synthetic-lethal partners.

Feature and label come from **different data sources**, so the task is not circular.

## Model & evaluation

1. Merge every TDL-labelled gene with its real features → one transparent CSV
   (`outputs/merged_training_data.csv`).
2. Median-impute the only ever-missing feature (conservation), then fit a
   **LightGBM multiclass** classifier (`class_weight="balanced"`).
3. Measure performance with **5-fold stratified out-of-fold predictions**: every
   gene is scored by a model that never trained on it. Report accuracy, balanced
   accuracy, macro/weighted F1, quadratic-weighted Cohen's κ (ordinal-aware),
   one-vs-rest ROC-AUC, log loss, per-class precision/recall/F1, and the confusion
   matrix.
4. Refit the final production model on all data.
5. Explain it with LightGBM split **gain** and mean |**SHAP**| feature importances
   (learned, not hand-set).

## From probabilities to an actionability score

The model emits P(tier=k) for k∈{0..3}. We derive:

- `expected_tier = Σ k·P(tier=k)` ∈ [0,3]
- `actionability_score = expected_tier / 3 × 100` ∈ [0,100]
- `p_druggable = P(Tchem) + P(Tclin)`

Genes are ranked by `actionability_score`.

## Reproducibility

Fixed `random_state=42` for the LightGBM model and the CV splitter. Every stage
writes a timestamped log under `outputs/logs/`. The exact merged training table is
versioned at `outputs/merged_training_data.csv`.
