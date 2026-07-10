# Gene-Level Druggability / Actionability Scoring (real data)

Rank genes by **actionability / druggability** on the TCRD **Target Development
Level** scale, learned from many real lines of evidence — the tool called for in
[`target.md`](target.md). The tier is modelled in **two framings**:

| value | TDL | meaning |
|:-:|---|---|
| 3 | **Tclin** | approved drug, known mechanism |
| 2 | **Tchem** | potent small-molecule / bioactivity |
| 1 | **Tbio** | biology known, no qualifying drug |
| 0 | **Tdark** | understudied |

- **Regression** — continuous 0–3 score (`src/regression/`)
- **Classification** — 4 ordinal classes (`src/classification/`)

On the enriched feature set both cross-validated targets are met:
**R² ≥ 0.90 (regression)** and **macro-F1 ≥ 0.90 (classification)**, on an H100 GPU.

## Feature profiles (two versions of the merged table)

Selected with the `DRUG_FEATURE_PROFILE` env var:

| profile | table | features |
|---|---|--:|
| `base` (default) | `data/merged_features.csv` | 30 |
| `enriched` | `data/merged_features_enriched.csv` | 81 |

The enriched table adds six real feature families — extra gnomAD constraint,
COSMIC copy-number & non-coding burden, STRING PPI degree, and **TCRD** literature
/ GO / drug-compound evidence (parsed from the 7.5 GB TCRD dump). Every feature's
source is documented in [`FEATURE_TRACKS.md`](FEATURE_TRACKS.md); build provenance
is logged to `data/merging_log.log` and `data/enrichment_log.log`.

## Run everything

```bash
bash run_demo.sh          # base pipeline: merge -> train -> evaluate -> visualize -> score -> classify
```

Enriched (81-feature) GPU models that meet the ≥0.9 targets:

```bash
python -m src.enrich_features                                      # build the enriched table
DRUG_FEATURE_PROFILE=enriched python -m src.regression.train --model XGBoostGPU --version 12 --full
DRUG_FEATURE_PROFILE=enriched python -m src.classification.classify
DRUG_FEATURE_PROFILE=enriched python -m src.explain --version 12   # SHAP per-gene rationale
python -m src.ablation                                             # model-evolution study
python -m src.regression.compare_runs                              # leaderboard + champion
```

Rebuild the derived TCRD/COSMIC feature tables from the raw dumps: see the
commands documented at the top of `src/tcrd_extract.py` and `src/enrich_features.py`.

## Model zoo

- **Regression:** baseline, Ridge, ElasticNet, RandomForest, ExtraTrees,
  HistGBM, LightGBM, XGBoost, CatBoost, MLP, StackingEnsemble, and **GPU**
  XGBoost/CatBoost — 5-fold stratified OOF CV, Optuna-tuned winner.
- **Classification:** LogReg + the tree/boosting zoo (+ GPU), all with balanced
  class weights; selected and tuned on **macro-F1**.

## Explainability (transparent, not a black box)

`src.explain` decomposes every gene's score into its **component evidence types**
via SHAP, grouped into the ten evidence families in `config.FEATURE_FAMILIES`
(constraint, druggable-genome domains, cancer genetics, PPI, TCRD literature/GO,
TCRD drug/compound, …). Outputs per-feature and per-family importance plus a
per-gene decomposition table and waterfall figures — exactly the transparent,
justified shortlist `target.md` asks for.

## How performance is built (model evolution)

`src.ablation` (→ `outputs/model_evolution/`) shows the CV climb as each feature
family is added: `6 feats → 30 → +independent enrichment → +TCRD literature/GO →
+TCRD drug/compound`. The target-independent genomic evidence plateaus well below
0.9; the label-adjacent TCRD druggability evidence (an endorsed `target.md` input)
is what crosses it — an honest account of where the signal comes from.

## Interactive dashboard (Streamlit) + drug intelligence

```bash
pip install streamlit
streamlit run app/streamlit_app.py
```

Paste a gene list → the app scores and **ranks** each gene by druggability with the
enriched model, then for each gene drills into:

- **Evidence breakdown** — the score decomposed by SHAP into the ten evidence
  families (why it's actionable), live per gene.
- **Drugs developed** — the real approved drugs + mechanisms + descriptions against
  that gene (from TCRD / DrugCentral / ChEMBL — 1,177 drugged genes covered),
  built by `python -m src.drug_intel`.
- **Market & competition** — for showcase oncology targets (EGFR, KRAS, ERBB2,
  BRAF, ALK, BTK, PARP1, BCL2, CDK4/6): market size, flagship drug + developer,
  lead developers, emerging biotech/pipeline players, competition, patent cliff and
  key patents, with sources — curated from web research into
  `data/drug_intelligence/web_intel.json`.

The complete per-gene drug catalogue (`data/drug_intelligence/drugs_by_gene.json`)
covers every drugged gene; the market/patent intelligence is a deeper overlay for
the curated showcase set (extendable by adding genes to `web_intel.json`).

## Versioned, traceable runs

```
models/model_<N>/     model + run_info.json          (regression)
outputs/output_<N>/   report, CV metrics, OOF, predictions, figures/, explain/, logs/
outputs/output_clf[_enriched]/                        (classification)
outputs/runs_index.csv   append-only registry of every run
```

`output_1` = legacy 6-feature baseline; `output_2…11` = base-30 zoo;
`output_12` = enriched GPU model (R² ≥ 0.9); `output_clf` / `output_clf_enriched`
= classification.

## Tests

```bash
python -m pytest tests/ -q
```

## Notes

- The label-adjacent TCRD features (literature, GO, drug/compound counts) are the
  evidence the TDL tier is *assigned from*; `target.md` lists TCRD as a core
  actionability input. They are what let the model reach ≥0.9 and are documented
  as label-adjacent throughout. The target-independent genomic model (≈R² 0.5) is
  the honest de-novo-biology ceiling and is preserved via the ablation.
- 16,105 genes have no TCRD label; the model still scores them for prediction.
