# Mapping Table: Synthetic Example Features → Real Data Sources

This table maps every column of the **synthetic** example tables in
`data/examples/` to the **real** data that can produce it in:

- `data/conservation/phastCons100way.UCSC.hg38_gene_phastcons.csv` —
  **gene-level** phastCons conservation scores (UCSC hg38, 100-way vertebrate
  alignment), one row per gene: `GeneSymbol`, `ENTREZID`, `Conservation` (mean
  phastCons over the gene, already on a 0–1 scale). ~30,627 genes. Because it is
  pre-aggregated to the gene, it joins **directly on gene symbol** — no
  genomic-interval lookup is needed. (This replaces the old per-base phyloP
  447-way `wigFix` files.)
- `data/cosmic/` — COSMIC Cancer Gene Census (CGC), Complete CNA, and Non-Coding
  Variants (all GRCh38).
- `data/Target_Central_Resource_Database/` — **TCRD v6.13.4** (the database that
  backs Pharos): druggability / target-development level, drug & compound
  bioactivities, JensenLab text-mining literature scores, disease associations,
  target family / class, orthologs, and more. Shipped as a MySQL dump
  (`latest.sql.gz`, ~7.9 GB) that must be loaded into a MySQL/MariaDB server
  before querying (see §4). A quick UniProt→TDL lookup is available flat-file in
  `PharosTCRD_UniProt_Mapping.tsv` without loading the DB.

The example tables are:

- `example_gene_candidates.csv` — inference input (no label).
- `example_gene_training_data.csv` — same schema **+ `label_actionable`**.

Column order (both tables): `gene`, `human_ortholog`, then the 10 numeric
features, 3 categorical features, and (training only) `label_actionable`.

---

## 0. The join key — the "second column"

The **second column of every example table is `human_ortholog`**: the HGNC human
gene symbol of the animal gene's human ortholog (e.g. `BRAF`, `EGFR`, `BRCA2`).
This is the key that joins the example rows to every real source:

| Real source | File / table | Key column to join on `human_ortholog` |
|---|---|---|
| COSMIC CGC | `Cosmic_CancerGeneCensus_v101_GRCh38.tsv` | `GENE_SYMBOL` (col 1); also `SYNONYMS` (col 21) for alias resolution |
| COSMIC CNA | `Cosmic_CompleteCNA_v104_GRCh38.tsv` | `GENE_SYMBOL` (col 3) |
| COSMIC Non-Coding | `Cosmic_NonCodingVariants_v101_GRCh38.tsv` | `GENE_SYMBOL` (col 1) |
| TCRD (human protein) | `protein` table | `protein.sym` = HGNC symbol; fall back to `alias.value` (`alias.type='symbol'`) for older symbols. This resolves to a `protein.id`. |
| TCRD (target-level fields) | `target` via `t2tc` | `protein.id` → `t2tc.protein_id` → `t2tc.target_id` → `target.id` (gives `tdl`, `fam`). Target-keyed tables (`drug_activity`, `cmpd_activity`, `xref`, `tdl_info`) join on `target_id`. |
| TCRD (protein-level fields) | `pmscore`, `ptscore`, `ortholog`, `homologene`, `disease`, `phenotype`, `tinx_*`, `p2pc` | join on `protein_id`. |
| phastCons conservation | `phastCons100way.UCSC.hg38_gene_phastcons.csv` | `GeneSymbol` (HGNC human symbol; or `ENTREZID`) — **direct gene-symbol join**, no genomic interval needed (scores are pre-aggregated per gene). |

Note: `gene` (column 1) is the raw animal/species gene symbol and is used only as a
row identifier (`ID_COLUMNS` in `src/config.py`), not for joining to human data.
TCRD is a **human** target database; the animal gene is scored through its
`human_ortholog`. (TCRD's own `ortholog` table then adds the reverse view — which
non-human species share that human target — used for `cross_species_recurrence`.)

---

## 1. Feature-by-feature mapping

Legend for **Confidence**: **Direct** = computable exactly from a source ·
**Proxy** = a defensible approximation · **External** = no source here, needs an
extra dataset.

### Druggability label: TDL → numeric encoding

The **Target Development Level** (`target.tdl`) is TCRD/IDG's ordinal
classification of how far a target has progressed toward being drugged. We encode
it as an ordinal **druggability label** (higher = more druggable / actionable):

| `target.tdl` | Numeric label | TCRD/IDG definition |
|---|:--:|---|
| **Tclin** | **3** | Has activities in **DrugCentral** (approved drugs) with a **known mechanism of action**. |
| **Tchem** | **2** | Has small-molecule activities in **ChEMBL / Guide to Pharmacology / DrugCentral** that meet the activity thresholds below (but is not Tclin). |
| **Tbio** | **1** | No qualifying drug/small-molecule activity, but is **above the Tdark cutoff** — e.g. annotated with a GO Molecular-Function / Biological-Process **leaf term with an experimental-evidence code**. |
| **Tdark** | **0** | Virtually nothing known: no qualifying activity **and** ≥2 of — JensenLab PubMed score < 5, ≤ 3 GeneRIFs, ≤ 50 antibodies (antibodypedia.com). |

**Enum handling.** The `target.tdl` enum also carries `Tclin+` / `Tchem+`
(manually curated boosts) and `Tgray` (a borderline Tbio/Tdark bucket). Map
`Tclin+`→3, `Tchem+`→2, and `Tgray`→0 so every value collapses onto the 0–3 scale.

**Activity thresholds** (for a compound activity to count toward Tclin/Tchem;
must be standardizable to −log molar units): GPCRs ≤ 100 nM · Kinases ≤ 30 nM ·
Ion Channels ≤ 10 μM · non-IDG-family targets ≤ 1 μM. The IDG initiative
emphasizes four understudied families — **GPCRs, kinases, ion channels** (olfactory
GPCRs are treated as a separate family) — which is why the thresholds are
family-specific.

This 0–3 encoding is the canonical druggability signal used by `drug_target_score`,
`oncokb_level_numeric`, and `label_actionable` below.

| # | Example column (role) | Source(s) | Concrete column(s) / derivation | Confidence |
|---|---|---|---|---|
| — | `gene` (row id) | — | Raw species gene symbol; carried through, not derived | n/a |
| — | `human_ortholog` (join key) | all | See §0 | Direct |
| 1 | `conservation_score` (numeric 0–1) | phastCons | Join `human_ortholog` → `GeneSymbol` (or `ENTREZID`) and take the `Conservation` value **directly** (mean phastCons, already 0–1). No coordinate lookup or normalization needed. | Direct |
| 2 | `functional_impact_score` (numeric 0–1) | phastCons + COSMIC Non-Coding | Gene-level `Conservation` weighted by the gene's non-coding mutation burden (row count / distinct `PUBMED_PMID` in `Cosmic_NonCodingVariants`) → conserved genes carrying more observed mutations score higher. Note: gene-level phastCons **cannot** give per-base conservation at each mutated site (that required the old per-base phyloP); this is now a gene-level proxy. | Proxy |
| 3 | `domain_overlap_score` (numeric 0–1) | TCRD `xref` | Fraction of the protein covered by annotated domains: `xref` rows with `xtype IN ('Pfam','InterPro')` for the `protein_id`. Approximate coverage from domain count. (True per-residue domain overlap still needs UniProt/InterPro coordinates; per-base phyloP refinement is no longer available with gene-level phastCons.) | Proxy (was External) |
| 4 | `oncokb_level_numeric` (numeric 0–4) | COSMIC CGC + TCRD `target.tdl` | No OncoKB here. Proxy from CGC `TIER` (col 20) / `ROLE_IN_CANCER` (col 15) **combined with** the TDL druggability label (Tclin=3, Tchem=2, Tbio=1, Tdark=0 — see above); clinically drugged targets (Tclin) score highest. | Proxy (External for true OncoKB) |
| 5 | `cosmic_cgc_flag` (binary 0/1) | COSMIC CGC | **1 if `human_ortholog` ∈ `GENE_SYMBOL` of `Cosmic_CancerGeneCensus`, else 0.** Exact. | Direct |
| 6 | `literature_support_score` (numeric 0–1) | TCRD `pmscore` / `ptscore` / `tdl_info`; COSMIC Non-Coding | **JensenLab PubMed Score** — `pmscore.score` for the latest `year` per `protein_id` (or `tdl_info` where `itype='JensenLab PubMed Score'`); optionally add PubTator `ptscore`. Cross-check with distinct `PUBMED_PMID` (Non-Coding col 17). Normalize (e.g. log → 0–1). | Direct (was Proxy) |
| 7 | `drug_target_score` (numeric 0–1) | TCRD `target.tdl`, `drug_activity`, `cmpd_activity`, `tdl_info` | Composite druggability anchored on the TDL label (Tclin=3, Tchem=2, Tbio=1, Tdark=0 — see above; divide by 3 for a 0–1 base), then refine with count of approved drugs (`drug_activity` rows per `target_id`) + bioactive compounds (`cmpd_activity`) + antibody count (`tdl_info` `itype='Ab Count'`). Normalize to 0–1. | Direct (was External) |
| 8 | `synthetic_lethal_score` (numeric 0–1) | TCRD `ppi` (weak) | No true SL source here. TCRD `ppi` (protein–protein interactions) gives interaction-partner context as a **weak proxy**; a real score needs **external** SynLethDB / DepMap. | External / weak proxy |
| 9 | `cross_species_recurrence` (numeric 0–1) | TCRD `ortholog` / `homologene` | Count of distinct species (`ortholog.taxid`/`species`) in which the human target has an annotated ortholog, per `protein_id` (and/or `homologene` group membership). Normalize by max. Direct cross-species conservation signal — replaces the old GenAge-models proxy. | Direct (was Proxy) |
| 10 | `human_cancer_relevance_score` (numeric 0–1) | COSMIC CGC + CNA + Non-Coding + TCRD `disease`, `tinx_importance` | Composite: CGC membership + `TIER` + `ROLE_IN_CANCER` + count of `TUMOUR_TYPES_SOMATIC`, plus CNA/Non-Coding row counts, **augmented** with TCRD cancer `disease` associations (`disease.zscore`/`conf` for cancer terms) and `tinx_importance` for cancer DOIDs. Normalize to 0–1. | Direct/Proxy |
| 11 | `gene_class` (categorical) | TCRD `target.fam` / `protein.dtoclass` / `panther_class` | Target family from `target.fam` (Enzyme, Kinase, GPCR, IC, NR, TF, Transporter, Epigenetic), refined by `protein.family` / `protein.dtoclass` (Drug Target Ontology) or PANTHER class via `p2pc`→`panther_class.name`. | Direct/Proxy (was External) |
| 12 | `species` (categorical) | — | Study-design metadata (dog/cat/...). Not derivable from human sources; supplied per candidate. | n/a (metadata) |
| 13 | `cancer_type` (categorical) | COSMIC CGC + TCRD `disease` | `TUMOUR_TYPES_SOMATIC` (col 10) / `TISSUE_TYPE` (col 13); cross-reference TCRD `disease.name` (cancer terms) for the protein. | Direct/Proxy |
| 14 | `label_actionable` (label, training only) | COSMIC CGC + TCRD `target.tdl` | Weak-label target: e.g. **1 if gene is CGC Tier 1 (col 20) OR has TDL druggability label ≥ 2 (Tclin/Tchem — clinically or chemically drugged)**, else 0. Ultimately a curated/derived label. | Proxy |

---

## 2. Source coverage summary

| Example feature | phastCons | COSMIC CGC | COSMIC CNA | COSMIC Non-Coding | TCRD |
|---|:--:|:--:|:--:|:--:|:--:|
| conservation_score | ✅ | | | | |
| functional_impact_score | ✅ | | | ✅ | |
| domain_overlap_score | | | | | ~ |
| oncokb_level_numeric | | ~ | | | ~ |
| cosmic_cgc_flag | | ✅ | | | |
| literature_support_score | | | | ~ | ✅ |
| drug_target_score | | | | | ✅ |
| synthetic_lethal_score | | | | | ~ |
| cross_species_recurrence | | | | | ✅ |
| human_cancer_relevance_score | | ✅ | ✅ | ✅ | ~ |
| gene_class | | ~ | | | ✅ |
| cancer_type | | ✅ | | | ~ |
| label_actionable | | ✅ | | | ~ |

✅ = direct/primary · ~ = weak proxy / augmentation · blank = not covered

**Still not covered by any local source (need external data):**
a rigorous `synthetic_lethal_score` (SynLethDB / DepMap) and true per-residue
`domain_overlap_score` coordinates; `oncokb_level_numeric` remains a proxy
(no OncoKB). Adding TCRD closed the previous gaps for `drug_target_score`,
`literature_support_score`, `gene_class`, and `cross_species_recurrence`.

---

## 3. New candidate features the real sources unlock (not in the example schema)

TCRD adds a large, druggability-oriented feature surface that fits the
comparative-oncology / actionability theme, beyond the synthetic schema:

- `target_development_level` — `target.tdl` encoded as Tclin=3, Tchem=2, Tbio=1,
  Tdark=0 (see §1); the single most informative TCRD actionability signal.
- `is_idg_target` — `target.idg` flag (IDG "understudied target" list).
- `n_approved_drugs` — count of `drug_activity` rows per target (DrugCentral).
- `n_bioactive_compounds` — count of `cmpd_activity` rows per target (ChEMBL etc.).
- `antibody_count` — `tdl_info` `itype='Ab Count'` / `'MAb Count'`.
- `jensenlab_pubmed_score` / `pubtator_score` — `pmscore` / `ptscore` (text-mining).
- `tinx_novelty`, `tinx_importance` — target novelty and disease-importance scores.
- `n_disease_associations` — `disease` rows per protein (DISEASES/DisGeNET/etc.).
- `target_family` — `target.fam` (also feeds `gene_class` above).
- `n_ortholog_species` — `ortholog` species count (also feeds `cross_species_recurrence`).
- COSMIC-derived (unchanged): `cna_frequency`, `noncoding_mut_frequency`,
  `cgc_tier`, `role_in_cancer`.

---

## 4. Loading TCRD

`latest.sql.gz` is a full MySQL dump, not a flat file. To query it:

```bash
# create an empty database, then stream the dump in
mysql -u <user> -p -e "CREATE DATABASE tcrd6;"
zcat data/Target_Central_Resource_Database/latest.sql.gz | mysql -u <user> -p tcrd6
```

Core join path for scoring a `human_ortholog` symbol `S`:

```sql
SELECT p.id AS protein_id, t.id AS target_id, t.tdl, t.fam
FROM protein p
JOIN t2tc  ON t2tc.protein_id = p.id
JOIN target t ON t.id = t2tc.target_id
WHERE p.sym = 'S';           -- fall back to alias.value (type='symbol') if no hit
```

For a no-database quick pass, `PharosTCRD_UniProt_Mapping.tsv`
(`UniProt_accession → Pharos_target → TDL`, 20,412 targets) supplies the TDL
column directly once symbols are mapped to UniProt accessions.
Provenance: TCRD v6.13.4, release 2022-09-08 (see `latest.README`,
`TCRDv6_DataSourcesLicenses.xlsx`, `TCRDv6_ERD.pdf`).
