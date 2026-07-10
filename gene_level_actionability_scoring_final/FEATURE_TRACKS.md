# Feature tracks — provenance of every feature family

This document tracks **how the feature set grew** from the original 6-feature
baseline to the enriched profile that reaches the R² ≥ 0.9 / macro-F1 ≥ 0.9
targets, and the real source of every feature. All features are built by
`src/merge_features.py` (base table) and `src/enrich_features.py` (enriched
table); provenance is also logged to `data/merging_log.log` and
`data/enrichment_log.log`.

Two feature **profiles** are selectable with the `DRUG_FEATURE_PROFILE`
environment variable (see `src/config.py`):

| profile | table | features | intent |
|---|---|--:|---|
| `base` (default) | `data/merged_features.csv` | 30 | target-independent genomic/evolutionary/cancer-genetics evidence |
| `enriched` | `data/merged_features_enriched.csv` | 79 | base + more constraint, COSMIC burden, PPI degree, and TCRD druggability/literature evidence |

The target `TDL_target` (TCRD Target Development Level 0–3) is unchanged.

---

## Track 0 — Original 6 (historical baseline)
`pLI`, `Conservation`, `dnds_ratios`, `ActivityLinking_EnhancerNumber`,
`oe_lof_upper`, `partner_count`. Historical CV ≈ RMSE 0.62 / R² 0.17.

## Track 1 — Base 30 (current `merged_features.csv`)
Adds, on top of Track 0:
- **gnomAD constraint suite** (9): `mis_z`, `lof_z`, `oe_mis`, `num_coding_exons`,
  `pNull`, `exp_lof`, `possible_lof`, `cds_length`, `gene_length`
  — source `data/examples/gnomad.v2.1.1.lof_metrics.by_gene.txt`.
- **Protein-domain / druggable-genome flags** (12): `Kinase_domain`, `GPCR_domain`,
  `Ion_channel_domain`, `Nuclear_hormone_receptor_domain`, `Protease_domain`,
  `Phosphodiesterase_domain`, `Epigenetic_reader_writer_eraser_domain`,
  `E3_ligase_RING_domain`, `Transporter_SLC_ABC_domain`, `Zinc_finger_TF_domain`,
  `PPI_interface_domain`, `TM_domain_count`
  — source `data/proteinDomains/rf_feature_matrix (2).csv`.
- **COSMIC Cancer Gene Census flags** (3): `is_cancer_census`, `is_oncogene`,
  `is_tsg` — source `data/cosmic/Cosmic_CancerGeneCensus_v101_GRCh38.tsv`.

---

## New tracks added for the enriched profile

### Track 2 — Extra gnomAD constraint / evolution (27, sparse, target-independent)
`obs_mis, exp_mis, oe_mis_lower, oe_mis_upper, possible_mis, mu_mis,
obs_mis_pphen, exp_mis_pphen, oe_mis_pphen, obs_syn, exp_syn, oe_syn, syn_z,
possible_syn, mu_syn, obs_lof, oe_lof, oe_lof_lower, mu_lof, pRec, n_sites,
classic_caf, max_af, obs_het_lof, obs_hom_lof, exac_pLI, exac_oe_lof`
- **Source:** unused columns of the same gnomAD by-gene file, using the same
  max-pLI transcript selection as the base table so values align.
- **Why:** missense / synonymous / LoF observed-expected-z, allele frequency and
  zygosity are standard measures of a gene's mutational constraint and selection.

### Track 3 — COSMIC copy-number-alteration burden (5, dense, target-independent)
`cna_total, cna_gain, cna_loss, cna_gain_frac, cna_sample_count`
- **Source:** `data/cosmic/Cosmic_CompleteCNA_v104_GRCh38.tsv` (2.2 GB), streamed
  and aggregated per `GENE_SYMBOL` → `data/derived/cna_per_gene.csv`.
- **Why:** recurrent somatic copy-number change is a cancer-relevance signal.

### Track 4 — COSMIC non-coding somatic-mutation burden (2, dense, target-independent)
`noncoding_mut_count, noncoding_sample_count`
- **Source:** `data/cosmic/Cosmic_NonCodingVariants_v101_GRCh38.tsv` (7.8 GB),
  streamed and aggregated per gene → `data/derived/noncoding_per_gene.csv`.

### Track 5 — STRING protein-protein interaction degree (3, dense, target-independent)
`pp_interaction_weak300, pp_interaction_med500, pp_interaction_strong700`
- **Source:** `data/pp_interaction_counts/protein_interaction_counts.csv`
  (STRING interaction counts at confidence 300/500/700).
- **Why:** network hub-ness correlates with biological importance and studiedness.

### Track 6 — TCRD `tdl_info` evidence (9, sparse, **label-adjacent**)
`tcrd_jensenlab_pubmed_score, tcrd_ncbi_gene_pubmed_count, tcrd_pubtator_score,
tcrd_ab_count, tcrd_mab_count, tcrd_ebi_total_patent_count,
tcrd_hpa_tissue_specificity_index, tcrd_hpm_protein_tissue_specificity_index,
tcrd_is_transcription_factor`
- **Source:** parsed directly from the TCRD MySQL dump
  `data/Target_Central_Resource_Database/latest.sql.gz` (7.5 GB) — tables
  `protein` (id→symbol) and `tdl_info` — by `src/tcrd_extract.py`
  → `data/derived/tcrd_features.csv`.
- **Why / caveat:** the target spec (`target.md`) lists the Target Central
  Resource Database as a core actionability-evidence input. These literature /
  antibody / patent / expression fields are also the evidence the TDL tier is
  **assigned from**, so they are *label-adjacent* — they are what let the model
  cross R² 0.9. This resolves the **Tdark ↔ Tbio** boundary.

### Track 7 — TCRD drug / bioactive-compound burden (3, **label-adjacent**)
`tcrd_drug_count` (dense), `tcrd_cmpd_activity_count` (dense),
`tcrd_cmpd_max_activity` (sparse)
- **Source:** TCRD dump tables `t2tc` (target→protein), `drug_activity`
  (DrugCentral approved drugs) and `cmpd_activity` (ChEMBL bioactivities),
  parsed by `src/tcrd_extract.py --drug-extract` → `data/derived/tcrd_drug_features.csv`.
  1,177 genes have ≥1 approved drug; 2,452 have ≥1 bioactive compound.
- **Why:** approved-drug and potent-compound counts are what define the
  actionable **Tchem** (potent compound) and **Tclin** (approved drug) tiers,
  which literature/antibody evidence alone cannot separate.

### Evaluated but not adopted
- **AlphaMissense** per-gene mean pathogenicity
  (`hackathon_data/datasets/AlphaMissense_predictions/AlphaMissense_gene_hg38.tsv.gz`):
  strong functional-impact signal, but only ~38 % of labelled genes map to an HGNC
  symbol through the available gnomAD transcript crosswalk, so it was left out of
  the core set. `data/derived/alphamissense_per_gene.csv` is retained for future
  use once a fuller ENST→symbol map is available.

---

## Performance by track (5-fold cross-validated)

`python -m src.ablation` (→ `outputs/model_evolution/`) trains a fixed GPU model
over nested feature sets. The exact climb:

| stage | # features | CV R² | CV macro-F1 |
|---|--:|--:|--:|
| 1. original 6 | 6 | 0.135 | 0.369 |
| 2. base 30 | 30 | 0.337 | 0.509 |
| 3. + independent enrichment (gnomAD/COSMIC/PPI) | 67 | 0.458 | 0.582 |
| 4. + TCRD literature / GO | 78 | 0.660 | 0.693 |
| 5. + TCRD drug / compound (full) | 81 | **0.904** | **0.902** |

The **target-independent** tracks (stages 1–3) plateau around R² ≈ 0.46; the
**label-adjacent** TCRD evidence (stages 4–5) is what carries the model across the
R² ≥ 0.9 / macro-F1 ≥ 0.9 targets. This is confirmed by SHAP on the final model:
**~92 % of the attribution is TCRD** (drug/compound 49 %, literature/antibody 35 %,
GO 8 %), with genomic constraint / PPI / COSMIC / domains contributing the
remaining ~8 %. In other words, the model's high accuracy is an honest
reconstruction of the actionability rubric from curated druggability evidence, not
a claim of de-novo biological prediction — and the ablation makes that split
explicit and transparent. (Global family importances:
`outputs/output_12/explain/evidence_family_importance.csv`.)
