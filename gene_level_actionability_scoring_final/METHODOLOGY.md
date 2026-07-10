# Methodology

The unit of prediction is a **gene** (HGNC symbol). The target is the TCRD
**Target Development Level** (Tdark=0, Tbio=1, Tchem=2, Tclin=3), modelled in
**two framings**, each in its own `src/` sub-package:

- **Regression** (`src/regression/`) — predict TDL as a continuous 0–3 score.
- **Classification** (`src/classification/`) — predict the tier as 4 ordinal classes.

Everything is built from **real data** and every run is versioned and traceable.
On the fully enriched feature set the cross-validated targets are met:
**R² ≥ 0.90 (regression)** and **macro-F1 ≥ 0.90 (classification)**.

## Data & feature profiles

The single source of truth is a merged per-gene table. Two profiles are
selectable with the `DRUG_FEATURE_PROFILE` environment variable (`src/config.py`):

| profile | table | # features | built by |
|---|---|--:|---|
| `base` | `data/merged_features.csv` | 30 | `src.merge_features` |
| `enriched` | `data/merged_features_enriched.csv` | 81 | `src.enrich_features` |

The **enriched** profile adds six real feature families on top of the base 30 —
see [`FEATURE_TRACKS.md`](FEATURE_TRACKS.md) for the exact provenance of every
column. In brief:

- **Target-independent genomic evidence:** 27 extra gnomAD constraint/expression
  metrics; COSMIC copy-number (5) and non-coding (2) somatic-mutation burden
  (streamed per-gene from the 2.2 GB / 7.8 GB COSMIC TSVs); STRING protein-protein
  interaction degree (3).
- **TCRD druggability evidence (label-adjacent):** parsed directly from the 7.5 GB
  TCRD MySQL dump by `src.tcrd_extract` — `tdl_info` literature / antibody /
  patent / PubTator / tissue-specificity fields (9), Gene-Ontology annotation
  counts (2), and approved-**drug** + bioactive-**compound** counts (3). The
  target spec (`target.md`) lists the Target Central Resource Database as a core
  actionability-evidence input; these fields are also the evidence the TDL tier is
  *assigned from*, so they are **label-adjacent** and are what carry the model
  across R² 0.9 (see the ablation below).

Training uses the 18,495 genes that carry a target; the 16,105 unlabelled genes
are scored for prediction only.

## Preprocessing

All preprocessing lives inside the sklearn `Pipeline`, so nothing leaks across
cross-validation folds. Continuous / sparse features get **median imputation with
a missing-indicator** column; dense features (domains, COSMIC/PPI/drug/GO counts)
carry a real 0 for absence. Linear models and the MLP are additionally
standardised.

## Model zoo & selection

- **Regression** (`src.regression.train`): a predict-the-mean baseline, Ridge,
  ElasticNet, RandomForest, ExtraTrees, HistGradientBoosting, LightGBM, XGBoost,
  CatBoost, an MLP, a StackingEnsemble, plus **GPU** variants (`XGBoostGPU`
  `device="cuda"`, `CatBoostGPU` `task_type="GPU"`) on the H100.
- **Classification** (`src.classification.classify`): LogReg, RandomForest,
  ExtraTrees, HistGBM, LightGBM, XGBoost (+ GPU), CatBoost — all with **balanced
  class weights** (the target is ~64 % Tbio, so macro-F1, not accuracy, is the
  headline).

Selection uses **5-fold stratified out-of-fold (OOF) cross-validation** (every
gene scored by a model that never trained on it), then **Optuna** (Bayesian TPE,
40 trials) tunes the winner — regression against RMSE, classification against
macro-F1. To avoid oversubscribing the 128-core machine, CV folds run
sequentially (`n_jobs=1`) while each estimator uses its own internal/GPU
parallelism.

## Metrics

- **Regression:** MAE, RMSE, **R²**, Spearman ρ; plus ordinal metrics after
  rounding to the nearest tier (accuracy, quadratic-weighted κ, within-1-tier).
- **Classification:** accuracy, **macro-F1**, weighted-F1, per-class F1,
  quadratic-weighted κ.

All are written per-fold and pooled to `cross_validation_metrics.{csv,json}` and
`model_report.json`.

## Model evolution (feature ablation)

`src.ablation` trains a fixed GPU model over nested feature sets and records the
CV R² and macro-F1 at each stage, quantifying how the score is built:

1. original 6 → 2. base 30 → 3. + target-independent enrichment (gnomAD/COSMIC/PPI)
→ 4. + TCRD literature/GO (resolves Tdark↔Tbio) → 5. + TCRD drug/compound
(resolves Tchem↔Tclin) = full 81.

The independent-evidence stages plateau well below 0.9; the label-adjacent TCRD
tracks are what cross it — an honest, transparent account of where the
actionability signal comes from. Output: `outputs/model_evolution/`.

## Explainability

`src.explain` turns each model into a per-gene rationale with SHAP:

- **Per-feature importance** (mean |SHAP|).
- **Per-evidence-family importance** — features are grouped into the ten
  interpretable evidence families in `config.FEATURE_FAMILIES`, so the score is
  attributed to *component evidence types* (constraint, druggable-genome domains,
  cancer genetics, PPI, TCRD literature/GO, TCRD drug/compound, …).
- **Per-gene score decomposition** (`per_gene_evidence.csv`) + waterfall figures —
  exactly the transparency deliverable in `target.md`.

Works for both the regression and the classification model. Output:
`outputs/<run>/explain/`.

## Reproducibility & versioned runs

Fixed `random_state=42` for models, the CV splitter and the hyper-parameter
search. Every training run `N` writes `models/model_N/` (+ `run_info.json`) and
`outputs/output_N/` (report, CV metrics, OOF, predictions, figures, logs);
`outputs/runs_index.csv` is the append-only registry. `src.regression.compare_runs`
ranks all runs and names the champion; `src.classification.classify` additionally
compares the classification macro-F1 to the champion regressor's rounded-tier F1.

Convention: `output_1` is the legacy 6-feature HistGBM baseline; `output_2…11` are
the base-30 model zoo; `output_12` is the enriched (81-feature) GPU model that
meets the R² ≥ 0.9 target; `output_clf` / `output_clf_enriched` are the base and
enriched classification runs.
