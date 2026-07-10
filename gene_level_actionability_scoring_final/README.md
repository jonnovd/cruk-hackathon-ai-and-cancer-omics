# Gene-Level Druggability Scoring (regression, real data)

Predict a gene's **druggability** as a continuous score on the TCRD **Target
Development Level** scale — **treated as regression, 0–3**:

| value | TDL | meaning |
|:-:|---|---|
| 3 | **Tclin** | approved drug, known mechanism |
| 2 | **Tchem** | potent small-molecule / bioactivity |
| 1 | **Tbio** | biology known, no qualifying drug |
| 0 | **Tdark** | understudied |

Everything is built from **real data**. The single source of truth for training
is [`data/merged_features.csv`](data/merged_features.csv) (built by
`src.merge_features`, provenance in [`data/merging_log.log`](data/merging_log.log)).

## Features & target (all real) — 30 features in 3 families

| family | columns | source |
|---|---|---|
| constraint / evolution | `pLI`, `oe_lof_upper`, `mis_z`, `lof_z`, `oe_mis`, `pNull`, `exp_lof`, `possible_lof`, `num_coding_exons`, `cds_length`, `gene_length` | gnomAD v2.1.1 LoF metrics |
| conservation / selection | `Conservation`, `dnds_ratios`, `ActivityLinking_EnhancerNumber` | phastCons100way, human–mouse dN/dS, enhancer links |
| synthetic lethality | `partner_count` | synthetic-lethal partner count |
| protein domain / target family | `Kinase_domain`, `GPCR_domain`, `Ion_channel_domain`, `Nuclear_hormone_receptor_domain`, `Protease_domain`, `Phosphodiesterase_domain`, `Epigenetic_..._domain`, `E3_ligase_RING_domain`, `Transporter_SLC_ABC_domain`, `Zinc_finger_TF_domain`, `PPI_interface_domain`, `TM_domain_count` | UniProt-derived domain matrix (the "druggable genome") |
| cancer genetics | `is_cancer_census`, `is_oncogene`, `is_tsg` | COSMIC Cancer Gene Census (dense 0/1 flags) |
| **target** | `TDL_target` | TCRD / Pharos TDL → 0–3 |

The original pipeline used only the first 6 of these. Adding the gnomAD
constraint z-scores, the protein-domain / target-family flags (the classic
druggable genome), and COSMIC census membership (as **dense** 0/1 flags — so the
old sparsity objection no longer applies) is the single largest performance lift.
Target and features come from independent sources, so the task is not circular.

## Run everything

```bash
bash run_demo.sh
```

Builds the merged table → trains + cross-validates + selects the best model →
evaluates → renders figures → scores every gene. ~1 min. Needs only the small
flat files (not the 7.9 GB TCRD SQL dump).

## Model zoo (cross-validated) — 10 modern regressors, each its own run

`src.train` evaluates a modern regressor zoo — predict-the-mean baseline, Ridge,
ElasticNet, RandomForest, ExtraTrees, HistGradientBoosting, **LightGBM,
XGBoost, CatBoost**, an **MLP** neural net, and a **StackingEnsemble** (LightGBM +
XGBoost + HistGBM → Ridge meta-learner) — with **5-fold stratified out-of-fold
cross-validation**, then **Optuna** (Bayesian TPE, 40 trials) tunes the winner.
Selection is by **RMSE** (not MAE: the target is ~64% Tbio, so MAE is minimised by
a constant predictor; RMSE/Spearman/κ reward resolving the real tiers).

```bash
python -m src.train --all-models    # trains every model as output_2..output_N
python -m src.compare_runs          # leaderboard + champion across all runs
```

Each model family gets a **fully traceable run** (`models/model_N/` +
`outputs/output_N/`). `outputs/model_leaderboard.{csv,png}` ranks them all;
`output_1` is retained as the legacy 6-feature HistGBM baseline for comparison.
Enriching the features lifts honest OOF performance sharply — e.g. RMSE
0.624 → ~0.55, Spearman 0.42 → ~0.55, quadratic-κ 0.20 → ~0.45. See
`outputs/model_leaderboard.csv` for the exact champion and per-model numbers.

Face validity is strong: the top genome-wide druggability predictions are drug
targets and druggable-family genes (kinases, ion channels, GPCRs); olfactory
receptors and understudied genes score lowest.

## Versioned, traceable runs

Every training run is versioned so a model always maps to its outputs:

```
models/model_<N>/     druggability_regressor.joblib + run_info.json
outputs/output_<N>/   report, CV metrics, OOF, predictions, figures/, logs/
outputs/runs_index.csv   append-only registry of every run (metrics + paths)
```

`python -m src.train` auto-increments to the next unused `N` (or pass
`--version N` to overwrite a run). Downstream stages default to the **latest**
run; target a specific one with `--version N`:

```bash
python -m src.train                 # -> models/model_2, outputs/output_2
python -m src.evaluate  --version 1
python -m src.visualize --version 1
python -m src.score     --version 2
```

`outputs/runs_index.csv` lets you compare every model at a glance (version,
timestamp, best model, MAE/RMSE/R²/Spearman, paths).

## Outputs (per run, under `outputs/output_<N>/`)

| file | contents |
|---|---|
| `cross_validation_metrics.csv` / `.json` | **headline MAE / RMSE / R² / Spearman**, per-fold + pooled |
| `model_selection.csv` | every candidate's CV metrics |
| `model_report.json` | full provenance, best params, OOF metrics, per-tier error, importances |
| `oof_predictions.csv` | per-gene out-of-fold prediction (honest) |
| `feature_importance.csv` | permutation (+ native) importance |
| `druggability_predictions.csv` | **druggability score for all 34,600 genes**, ranked |
| `evaluation_metrics.json` / `.csv` | in-sample metrics |
| `figures/*.png` | 10 performance & data figures |
| `logs/*.log` | timestamped per-stage logs |

## Pipeline stages

```bash
python -m src.merge_features   # data/merged_features.csv (+ merging_log.log)
python -m src.train            # model selection + tuning + CV metrics + artifacts
python -m src.evaluate         # in-sample metrics
python -m src.visualize        # outputs/figures/
python -m src.score            # rank every gene by predicted druggability
```

Score your own genes (CSV with the 6 feature columns, or a slice of the merged table):

```bash
python -m src.score --genes my_genes.csv --output outputs/my_scores.csv
```

## Druggability score

The regressor outputs a continuous 0–3 value. `src.score` reports it directly
plus `druggability_score` (0–100), the rounded `predicted_TDL` tier, and a rank.

## Tests

```bash
python -m pytest tests/ -q
```

## Notes / limitations

- Among the 18,495 labelled genes the features are 87–100% complete; the few gaps
  are median-imputed with a missing-indicator, so trees can exploit missingness.
- Predictions are **conservative** (compressed toward the mean) because the
  genome-wide features are only moderately predictive of drug/literature-driven
  TDL — the *ranking* is reliable (Spearman 0.42) even where the absolute tier is not.
- 16,105 genes have no TCRD label; the model predicts a druggability score for
  them (the practically useful output for un-annotated targets).
