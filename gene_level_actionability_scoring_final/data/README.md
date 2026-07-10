# Data

Datasets for the gene-level actionability scoring system, grouped by source and role.

```
data/
├── examples/       Demo inputs used by run_demo.sh, the README commands, and tests
│   ├── example_gene_candidates.csv        genes to score (no label column)
│   ├── example_gene_training_data.csv     labelled genes (has label_actionable)
│   └── (supporting reference tables: PharosTCRD_UniProt_Mapping_with_gene_names.csv,
│        gnomad.v2.1.1.lof_metrics.by_gene.txt, human_mouse_dnds_ratios.csv,
│        phastCons100way.UCSC.hg38_gene_phastcons.csv, 1-s2.0-S0002929720300124-mmc2.xlsx)
│
├── cosmic/         COSMIC (GRCh38) reference dumps + their upstream READMEs
│   ├── Cosmic_CancerGeneCensus_v101_GRCh38.tsv     curated cancer-driver gene census
│   ├── Cosmic_CompleteCNA_v104_GRCh38.tsv          copy-number alterations
│   ├── Cosmic_NonCodingVariants_v101_GRCh38.tsv    non-coding variants
│   └── README_Cosmic_*.txt                         column descriptions per file
│
├── conservation/   Multi-species conservation scores
│   └── hg38.447way.phyloP/    per-chromosome phyloP wigFix tracks + md5sum.txt
│
├── Target_Central_Resource_Database/   TCRD v6.13.4 — the database behind Pharos / IDG-KMC
│   ├── latest.sql.gz                       full MySQL dump (~7.9 GB); load before querying (see mapping_table.md §4)
│   ├── PharosTCRD_UniProt_Mapping.tsv      quick UniProt_accession → Pharos_target → TDL lookup (no DB load needed)
│   ├── TCRDv6_ERD.pdf                       entity-relationship diagram
│   ├── TCRDv6_DataSourcesLicenses.xlsx      upstream data sources + licenses
│   └── latest.README                        TCRD release notes (v6.13.4, 2022-09-08)
│
├── cache/          Precomputed per-gene aggregates (JSON) to avoid re-scanning the large sources
│   ├── cna_gene_counts.json                COSMIC CNA row counts per gene
│   ├── noncoding_gene_counts.json          COSMIC Non-Coding variant counts per gene
│   └── phylop_conservation.json            per-gene phyloP conservation aggregates
│
├── mapping_table.md   How each synthetic example feature maps to the real sources above
└── README.md          This file
```

## Notes

- Only the files under `examples/` (and these Markdown docs) are tracked in git; the
  COSMIC, conservation, and TCRD files are large third-party downloads and are kept
  out of version control.
- TCRD replaces the earlier `gene_sets/` lists (GenAge / LongevityMap): it supplies
  druggability / Target Development Level (TDL), drug & compound bioactivities,
  text-mining literature scores, disease associations, target family, and orthologs.
  See `mapping_table.md` for the feature-by-feature mapping and the TDL druggability
  encoding (Tclin=3, Tchem=2, Tbio=1, Tdark=0).
- `latest.sql.gz` is a MySQL dump, not a flat file — load it into MySQL/MariaDB
  (`zcat latest.sql.gz | mysql <db>`) before querying, or use the flat-file
  `PharosTCRD_UniProt_Mapping.tsv` for a quick TDL-only pass.
- COSMIC, phyloP, and TCRD files retain their original upstream filenames (version /
  release encoded in the name) so provenance stays traceable.
