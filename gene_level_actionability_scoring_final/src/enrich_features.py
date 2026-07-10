"""Build the ENRICHED real-data feature table on top of merged_features.csv.

Adds three more real, per-gene signal families to the 30-feature base table:

  A. gnomAD extra constraint/expression columns (config.GNOMAD_EXTRA_FEATURES) —
     missense / synonymous / LoF observed-expected-z, allele frequency, zygosity
     and ExAC replication metrics, from the same gnomAD by-gene file. Independent
     of the drug-development target.
  B. COSMIC copy-number-alteration burden per gene (config.COSMIC_CNA_FEATURES)
     and non-coding somatic-mutation burden (config.COSMIC_NC_FEATURES), streamed
     from the large COSMIC TSVs into data/derived/*_per_gene.csv. Independent of
     the target.
  C. TCRD tdl_info evidence per gene (config.TCRD_FEATURES): JensenLab PubMed
     score, antibody / patent / PubTator counts, expression, etc. These are the
     evidence the TDL tier is ASSIGNED from, so they are **label-adjacent** — they
     make the target highly predictable by design. Documented as such wherever the
     enriched model is reported.

Sparse features (gnomAD extra, TCRD) are outer-joined (missing -> 'N/A', imputed
downstream). Dense COSMIC burdens are left-joined (missing -> 0, a real absence).

Output: data/merged_features_enriched.csv  (+ data/enrichment_log.log)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

DATA = config.DATA_ROOT
DERIVED = DATA / "derived"
GNOMAD = DATA / "examples" / "gnomad.v2.1.1.lof_metrics.by_gene.txt"
CNA_PER_GENE = DERIVED / "cna_per_gene.csv"
NC_PER_GENE = DERIVED / "noncoding_per_gene.csv"
TCRD_PER_GENE = DERIVED / "tcrd_features.csv"
TCRD_DRUG_PER_GENE = DERIVED / "tcrd_drug_features.csv"
PPI_FILE = DATA / "pp_interaction_counts" / "protein_interaction_counts.csv"
TCRD_GO_PER_GENE = DERIVED / "tcrd_go_features.csv"
ALPHAMISSENSE_PER_GENE = DERIVED / "alphamissense_per_gene.csv"
BGEE_PER_GENE = DERIVED / "bgee_per_gene.csv"

OUT_CSV = config.ENRICHED_FILE
OUT_LOG = DATA / "enrichment_log.log"

_LOG: list[str] = []


def log(msg: str = "") -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}" if msg else ""
    print(line)
    _LOG.append(line)


def norm(sym) -> str:
    if sym is None or (isinstance(sym, float) and np.isnan(sym)):
        return ""
    s = str(sym).strip().strip('"').upper()
    return "" if s in {"", "NA", "NAN", "NONE", "."} else s


# --------------------------------------------------------------------------- #
# Sources                                                                      #
# --------------------------------------------------------------------------- #
def read_gnomad_extra() -> pd.DataFrame:
    """Extra gnomAD columns, using the SAME transcript the base table kept
    (max pLI, tie-break lowest oe_lof_upper) so values align with base pLI."""
    cols = ["gene", "pLI", "oe_lof_upper", *config.GNOMAD_EXTRA_FEATURES]
    g = pd.read_csv(GNOMAD, sep="\t", usecols=cols)
    g["gene"] = g["gene"].map(norm)
    g = g[g["gene"] != ""]
    for c in cols[1:]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = (g.sort_values(["pLI", "oe_lof_upper"], ascending=[False, True])
           .drop_duplicates("gene", keep="first"))
    log(f"gnomAD extra: {len(g):,} genes x {len(config.GNOMAD_EXTRA_FEATURES)} columns")
    return g[["gene", *config.GNOMAD_EXTRA_FEATURES]]


def read_cna() -> pd.DataFrame:
    c = pd.read_csv(CNA_PER_GENE)
    c["gene"] = c["gene"].map(norm)
    c = c[c["gene"] != ""].drop_duplicates("gene")
    denom = (c["cna_gain"] + c["cna_loss"]).replace(0, np.nan)
    c["cna_gain_frac"] = (c["cna_gain"] / denom).fillna(0.0).round(4)
    log(f"COSMIC CNA: {len(c):,} genes ({', '.join(config.COSMIC_CNA_FEATURES)})")
    return c[["gene", *config.COSMIC_CNA_FEATURES]]


def read_noncoding() -> pd.DataFrame:
    n = pd.read_csv(NC_PER_GENE)
    n["gene"] = n["gene"].map(norm)
    n = n[n["gene"] != ""].drop_duplicates("gene")
    log(f"COSMIC non-coding: {len(n):,} genes ({', '.join(config.COSMIC_NC_FEATURES)})")
    return n[["gene", *config.COSMIC_NC_FEATURES]]


def read_tcrd() -> pd.DataFrame:
    if not config.TCRD_FEATURES:
        log("TCRD features: none configured (skipping) — run src.tcrd_extract first")
        return pd.DataFrame({"gene": []})
    if not TCRD_PER_GENE.exists():
        raise FileNotFoundError(
            f"{TCRD_PER_GENE} not found — build it with:\n"
            f"  python -m src.tcrd_extract --extract <tcrd_extract.sql>")
    t = pd.read_csv(TCRD_PER_GENE)
    t["gene"] = t["gene"].map(norm)
    t = t[t["gene"] != ""].drop_duplicates("gene")
    have = [c for c in config.TCRD_FEATURES if c in t.columns]
    missing = [c for c in config.TCRD_FEATURES if c not in t.columns]
    if missing:
        log(f"WARNING: TCRD columns configured but absent from file: {missing}")
    log(f"TCRD evidence: {len(t):,} genes x {len(have)} columns (LABEL-ADJACENT)")
    return t[["gene", *have]]


def read_ppi() -> pd.DataFrame:
    """STRING protein-protein interaction degree at 3 confidence cut-offs."""
    if not PPI_FILE.exists():
        log(f"PPI counts: {PPI_FILE.name} not found — skipping")
        return pd.DataFrame({"gene": []})
    p = pd.read_csv(PPI_FILE).rename(columns={"gene_symbol": "gene"})
    p["gene"] = p["gene"].map(norm)
    p = p[p["gene"] != ""].drop_duplicates("gene")
    have = [c for c in config.PPI_FEATURES if c in p.columns]
    log(f"STRING PPI degree: {len(p):,} genes x {len(have)} columns")
    return p[["gene", *have]]


def read_alphamissense() -> pd.DataFrame:
    """AlphaMissense mean missense pathogenicity per gene (functional impact)."""
    if not ALPHAMISSENSE_PER_GENE.exists():
        log(f"AlphaMissense: {ALPHAMISSENSE_PER_GENE.name} not found — skipping")
        return pd.DataFrame({"gene": []})
    a = pd.read_csv(ALPHAMISSENSE_PER_GENE)
    a["gene"] = a["gene"].map(norm)
    a = a[a["gene"] != ""].drop_duplicates("gene")
    have = [c for c in config.ALPHAMISSENSE_FEATURES if c in a.columns]
    log(f"AlphaMissense: {len(a):,} genes x {len(have)} columns (target-independent)")
    return a[["gene", *have]]


def read_bgee() -> pd.DataFrame:
    """Bgee human expression breadth / level per gene (target-independent)."""
    if not BGEE_PER_GENE.exists():
        log(f"Bgee expression: {BGEE_PER_GENE.name} not found — skipping")
        return pd.DataFrame({"gene": []})
    b = pd.read_csv(BGEE_PER_GENE)
    b["gene"] = b["gene"].map(norm)
    b = b[b["gene"] != ""].drop_duplicates("gene")
    have = [c for c in config.BGEE_FEATURES if c in b.columns]
    log(f"Bgee expression: {len(b):,} genes x {len(have)} columns (target-independent)")
    return b[["gene", *have]]


def read_tcrd_go() -> pd.DataFrame:
    """Per-gene GO annotation counts (Tdark<->Tbio sharpener)."""
    if not TCRD_GO_PER_GENE.exists():
        log(f"TCRD GO features: {TCRD_GO_PER_GENE.name} not found — skipping "
            "(build with src.tcrd_extract --goa-extract)")
        return pd.DataFrame({"gene": []})
    t = pd.read_csv(TCRD_GO_PER_GENE)
    t["gene"] = t["gene"].map(norm)
    t = t[t["gene"] != ""].drop_duplicates("gene")
    have = [c for c in config.TCRD_GO_FEATURES if c in t.columns]
    log(f"TCRD GO annotation: {len(t):,} genes x {len(have)} columns (LABEL-ADJACENT)")
    return t[["gene", *have]]


def read_tcrd_drugs() -> pd.DataFrame:
    """Per-gene drug / bioactive-compound burden (Tclin / Tchem definers)."""
    drug_cols = [*config.TCRD_DRUG_COUNT_FEATURES, *config.TCRD_DRUG_POTENCY_FEATURES]
    if not TCRD_DRUG_PER_GENE.exists():
        log(f"TCRD drug features: {TCRD_DRUG_PER_GENE.name} not found — skipping "
            "(build with src.tcrd_extract --drug-extract)")
        return pd.DataFrame({"gene": []})
    t = pd.read_csv(TCRD_DRUG_PER_GENE)
    t["gene"] = t["gene"].map(norm)
    t = t[t["gene"] != ""].drop_duplicates("gene")
    have = [c for c in drug_cols if c in t.columns]
    log(f"TCRD drug/compound burden: {len(t):,} genes x {len(have)} columns (LABEL-ADJACENT)")
    return t[["gene", *have]]


# --------------------------------------------------------------------------- #
# Merge                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    log("ENRICH merged_features.csv -> merged_features_enriched.csv")
    log(f"run: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    base = pd.read_csv(config.DATA_ROOT / "merged_features.csv",
                       dtype=str, keep_default_na=False)
    base["gene"] = base["gene"].map(norm)
    log(f"base table: {base.shape[0]:,} genes x {base.shape[1]} columns")

    gnomad_extra = read_gnomad_extra()
    cna = read_cna()
    nc = read_noncoding()
    tcrd = read_tcrd()
    tcrd_drugs = read_tcrd_drugs()
    tcrd_go = read_tcrd_go()
    ppi = read_ppi()
    alphamissense = read_alphamissense()
    bgee = read_bgee()

    # Sparse sources (missing -> 'N/A'): gnomAD extra + TCRD evidence + potency +
    # target-independent AlphaMissense / Bgee.
    sparse_new = (config.GNOMAD_EXTRA_FEATURES + list(config.TCRD_FEATURES)
                  + config.TCRD_DRUG_POTENCY_FEATURES
                  + config.ALPHAMISSENSE_FEATURES + config.BGEE_FEATURES)
    merged = base.copy()
    for frame in (gnomad_extra, tcrd, tcrd_drugs, alphamissense, bgee):
        if not frame.empty:
            merged = merged.merge(frame, on="gene", how="left")
    # Dense sources (missing -> 0): COSMIC CNA + non-coding + PPI degree + GO.
    for frame in (cna, nc, ppi, tcrd_go):
        if not frame.empty:
            merged = merged.merge(frame, on="gene", how="left")

    dense_new = (config.COSMIC_CNA_FEATURES + config.COSMIC_NC_FEATURES
                 + config.TCRD_DRUG_COUNT_FEATURES + config.PPI_FEATURES
                 + config.TCRD_GO_FEATURES)
    for c in dense_new:
        merged[c] = pd.to_numeric(merged.get(c), errors="coerce").fillna(0)
        merged[c] = merged[c].map(lambda x: int(x) if float(x).is_integer() else x)
    # Sparse new columns: real value where present, else literal 'N/A'.
    for c in sparse_new:
        if c in merged.columns:
            v = pd.to_numeric(merged[c], errors="coerce")
            merged[c] = v.where(v.notna(), "N/A")
        else:
            merged[c] = "N/A"

    # Column order: gene, base features, new sparse, new dense, target last.
    target = config.TARGET
    base_feature_cols = [c for c in base.columns if c not in ("gene", target)]
    ordered = (["gene", *base_feature_cols, *config.GNOMAD_EXTRA_FEATURES,
                *list(config.TCRD_FEATURES), *config.TCRD_DRUG_POTENCY_FEATURES,
                *config.ALPHAMISSENSE_FEATURES, *config.BGEE_FEATURES,
                *dense_new, target])
    ordered = [c for c in ordered if c in merged.columns]
    merged = merged[ordered]

    # Coverage report.
    log("")
    log(f"enriched table: {merged.shape[0]:,} genes x {merged.shape[1]} columns "
        f"({merged.shape[1] - 2} features)")
    lab = int((merged[target] != "N/A").sum())
    log(f"labelled genes: {lab:,}")
    log("new-feature coverage among ALL genes / among LABELLED genes:")
    labelled_mask = merged[target] != "N/A"
    for c in [*config.GNOMAD_EXTRA_FEATURES, *list(config.TCRD_FEATURES)]:
        present = merged[c] != "N/A"
        log(f"   {c:<40} {int(present.sum()):6,d} / {int((present & labelled_mask).sum()):6,d}")
    for c in dense_new:
        nz = pd.to_numeric(merged[c], errors="coerce") != 0
        log(f"   {c:<40} {int(nz.sum()):6,d} nonzero / {int((nz & labelled_mask).sum()):6,d} labelled")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_CSV, index=False)
    OUT_LOG.write_text("\n".join(_LOG) + "\n")
    log("")
    log(f"WROTE {OUT_CSV}")
    log(f"WROTE {OUT_LOG}")
    print(f"\nWROTE {OUT_CSV}\nWROTE {OUT_LOG}")


if __name__ == "__main__":
    main()
