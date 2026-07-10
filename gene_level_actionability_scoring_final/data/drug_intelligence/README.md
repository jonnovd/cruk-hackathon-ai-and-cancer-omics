# Drug-intelligence data layer

The dashboard (`app/streamlit_app.py`) overlays two data sources on top of the
druggability model's per-gene score:

## 1. `drugs_by_gene.json` — complete per-gene drug catalogue (real, all genes)

Built by `python -m src.drug_intel` from the **TCRD** dump tables:
- `drug_activity` (DrugCentral **approved drugs** — the Tclin definer): per gene,
  the approved drug names, mechanism (`action_type`), description, ChEMBL id.
- `cmpd_activity` (ChEMBL / Guide-to-Pharmacology **bioactive compounds** — the
  Tchem definer): per-gene compound count and max measured potency.

Coverage: **2,673 genes** with drug/compound activity, **1,177** with ≥1 approved
drug. Gene mapping is `target_id → protein_id (t2tc) → HGNC symbol (protein)`.

## 2. `web_intel.json` — curated market / competition / patent intelligence (showcase set)

Deeper commercial intelligence for high-value oncology targets — **EGFR, KRAS,
ERBB2 (HER2), BRAF, ALK, BTK, PARP1, BCL2, CDK4, CDK6** — gathered via web research
(July 2026). Each record holds: market size / economics, flagship drug + developer
+ annual sales, lead developers, emerging biotech / pipeline players (the venture-
and acquisition-backed challengers, e.g. Revolution Medicines, Mirati, Nuvalent,
BeiGene), competitive landscape, patent-cliff / key-patent notes, and cited
sources.

This is a curated overlay, not exhaustive — extend it by adding gene records to
`web_intel.json` (same schema). For approved oncology drugs the developers are
large pharma; venture/PE backing is surfaced where relevant for the emerging
challengers named in each record.

> Note: market-size figures are analyst estimates that vary by source; each record
> cites the sources used. Treat as directional commercial context, not audited
> financials.
