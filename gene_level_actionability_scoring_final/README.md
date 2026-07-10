# Gene-Level Actionability Scoring (real data, TCRD-labelled)

Predict a gene's **druggability / actionability tier** from independent, real
reference data. The prediction target is the **TCRD Target Development Level
(TDL)** — the IDG/Pharos ordinal classification of how far a target has
progressed toward being drugged:

| label | TDL | meaning |
|:-:|---|---|
| 3 | **Tclin** | has an approved drug with known mechanism of action |
| 2 | **Tchem** | has potent small-molecule / bioactivity data |
| 1 | **Tbio** | biology known, but no qualifying drug activity |
| 0 | **Tdark** | understudied — almost nothing known |

This is a **4-class ordinal classification** problem over **18,590 genes**.

## What is real here

Everything. Nothing is synthetic or hand-set.

| role | source | file |
|---|---|---|
| **label** `tdl_label ∈ {0,1,2,3}` | TCRD / Pharos | `data/Target_Central_Resource_Database/` (flat `PharosTCRD_UniProt_Mapping`, gene-name enriched) |
| feature `conservation_score` | phastCons100way (gene-level) | `data/conservation/phastCons100way.UCSC.hg38_gene_phastcons.csv` |
| features `cosmic_cgc_flag`, `cgc_tier_score`, `is_oncogene`, `is_tsg`, `is_fusion`, `has_translocation_partner`, `somatic_flag`, `n_tumour_types_score` | COSMIC Cancer Gene Census | `data/cosmic/Cosmic_CancerGeneCensus_v101_GRCh38.tsv` |
| feature `synthetic_lethal_score` | SynLethDB-derived partner counts | `data/numSyntheticLethalPartners/synlethality.csv` |

The **feature set is exactly the one agreed in
[`data/features_we_agree.md`](data/features_we_agree.md)** (conservation + the
four COSMIC CGC fields TIER / ROLE_IN_CANCER / TRANSLOCATION_PARTNER / SOMATIC),
plus one extra real signal — the synthetic-lethal partner count. See
[`data/mapping_table.md`](data/mapping_table.md) for full field provenance.

**Not circular:** the label comes from TCRD (drug/target evidence) while the
features come from conservation + COSMIC + synthetic-lethality — none of them
encode the TDL directly. No feature is leaked from the label source.

## Run everything

```bash
bash run_demo.sh
```

This trains (with 5-fold cross-validation), evaluates, renders all figures, and
scores the example candidates. It needs only the small flat files above — **not**
the 7.9 GB TCRD SQL dump. First run ≈ 1–2 min.

## Pipeline stages

```bash
python -m src.dataset     # build outputs/merged_training_data.csv (the merged table)
python -m src.train       # cross-validate + fit final model + SHAP importances
python -m src.evaluate    # full multiclass metrics on the labelled set
python -m src.visualize   # 13 high-quality figures -> outputs/figures/
python -m src.score --genes data/examples/example_gene_candidates.csv
```

## Outputs (all under `outputs/`)

| file | contents |
|---|---|
| `merged_training_data.csv` | **the single merged training table** — gene, TDL label, all 10 features |
| `model_report.json` | task/provenance, CV metrics, per-class metrics, confusion matrix, hyper-params |
| `evaluation_metrics.json` / `.csv` | full multiclass metrics |
| `learned_feature_weights.csv` | gain + mean\|SHAP\| importance per feature |
| `oof_predictions.csv` | per-gene out-of-fold probabilities + derived actionability score |
| `cv_fold_metrics.csv` | per-fold metrics (stability) |
| `ranked_gene_actionability_scores.csv` | scored, ranked candidate genes |
| `figures/*.png` | 13 performance & data visualisations |
| `logs/*.log` | timestamped run logs for every stage |

## Actionability score

The model outputs a full probability distribution over the four tiers. From it:

- `predicted_tdl` — the most likely tier (arg-max)
- `expected_tier` = Σ k·P(tier=k)  ∈ [0, 3]
- `actionability_score` = `expected_tier` scaled to **0–100**
- `p_druggable` = P(Tchem or Tclin) — small-molecule tractability

## Honest performance (5-fold out-of-fold)

| metric | value | baseline |
|---|:-:|---|
| accuracy | 0.36 | 0.25 (chance, 4 classes) |
| balanced accuracy | 0.35 | 0.25 |
| macro F1 | 0.29 | — |
| quadratic-weighted κ | 0.16 | 0 (random) |
| ROC-AUC (OvR, macro) | 0.61 | 0.50 |

The agreed features carry **real but modest** signal for druggability: TDL is
driven largely by drug/literature evidence that these conservation/cancer-genomics
features only partially capture. Tdark is separated best (AUC 0.72). Metrics are
reported out-of-fold — every gene scored by a model that never saw it — so they
are not optimistic. See `outputs/figures/00_summary_card.png`.

## Scoring your own genes

Provide a CSV with a `gene` column (HGNC symbol; `human_ortholog` also accepted):

```bash
python -m src.score --genes my_genes.csv --output outputs/my_scores.csv
```

## Tests

```bash
python -m pytest tests/ -q
```

## Notes / limitations

- 1,367 genes (7%) lack a phastCons value; `conservation_score` is median-imputed
  for them. COSMIC/synthetic-lethal absence is treated as a genuine 0.
- 67 gene symbols map to several UniProt targets with different TDLs; the **most
  developed** (highest) tier wins.
- The full TCRD MySQL dump (`latest.sql.gz`) would unlock many more druggability
  features, but those would be circular with the TDL label and are deliberately
  excluded.
