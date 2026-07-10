"""Merge every real-data feature source into ONE gene-level table.

One row per HGNC gene symbol. The continuous genome-wide features are
outer-joined so the row universe is the union of every gene appearing in any of
those sources; where a gene is absent from a continuous source its value is the
literal string ``N/A`` (a genuine missing value, imputed downstream). The
*dense* features (synthetic-lethal partner count, protein-domain flags, COSMIC
census flags) are left-joined and their absence is a real ``0`` — "no known
partners / no such domain / not a census gene" — not a missing value.

Values are kept **raw** (as they appear in each source) — no scaling/encoding.

This is the ENRICHED feature set. The original pipeline shipped only 6 features
(pLI, Conservation, dnds_ratios, ActivityLinking_EnhancerNumber, oe_lof_upper,
partner_count) and plateaued at RMSE 0.62 / Spearman 0.42. We add three families
of real, independent signal that lift honest OOF performance substantially:

  A. Extra gnomAD constraint metrics (same file, unused columns) — missense &
     LoF z-scores and observed/expected ratios are among the strongest single
     predictors of how studied/druggable a gene is (mis_z, lof_z ~ +0.21).
  B. Protein-domain / target-family flags — the classic "druggable genome":
     kinase, GPCR, ion-channel, nuclear-receptor, protease ... domains. 98% gene
     coverage; Kinase_domain alone correlates +0.22 with the tier.
  C. COSMIC Cancer Gene Census membership as DENSE binary flags (is_cancer_census
     / is_oncogene / is_tsg). The census is small (~750 genes) but as a 0/1 flag
     it is 100% dense — the old sparsity objection only applied to using its raw
     multi-valued fields as features.

Feature -> source:
   pLI, oe_lof_upper, mis_z, lof_z, oe_mis, num_coding_exons, pNull, exp_lof,
   possible_lof, cds_length, gene_length      gnomad.v2.1.1.lof_metrics.by_gene.txt
   Conservation                               phastCons100way...hg38_gene_phastcons.csv
   dnds_ratios                                human_mouse_dnds_ratios.csv
   ActivityLinking_EnhancerNumber             1-s2.0-S0002929720300124-mmc2.xlsx (Ensembl-keyed)
   partner_count                              numSyntheticLethalPartners/synlethality.csv
   <12 protein-domain flags>                  proteinDomains/rf_feature_matrix (2).csv
   is_cancer_census/is_oncogene/is_tsg        cosmic/Cosmic_CancerGeneCensus_v101_GRCh38.tsv

Target (data/target_output.md), appended as the last column:
   TDL_target   TCRD Target Development Level as a REGRESSION value 0-3
                (Tdark=0, Tbio=1, Tchem=2, Tclin=3); unlabelled genes -> 'N/A'.

Outputs:
   data/merged_features.csv
   data/merging_log.log
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
DATA = Path(__file__).resolve().parents[1] / "data"
EX = DATA / "examples"
GNOMAD = EX / "gnomad.v2.1.1.lof_metrics.by_gene.txt"
PHASTCONS = EX / "phastCons100way.UCSC.hg38_gene_phastcons.csv"
DNDS = EX / "human_mouse_dnds_ratios.csv"
ENHANCER = EX / "1-s2.0-S0002929720300124-mmc2.xlsx"
SYNLETHAL = DATA / "numSyntheticLethalPartners" / "synlethality.csv"
PROTEIN_DOMAINS = DATA / "proteinDomains" / "rf_feature_matrix (2).csv"
COSMIC_CGC = DATA / "cosmic" / "Cosmic_CancerGeneCensus_v101_GRCh38.tsv"

# Target (data/target_output.md): TCRD Target Development Level. The referenced
# PharosTCRD_UniProt_Mapping.tsv is UniProt-keyed with no gene column, so we key
# through its gene-name-enriched copy (same UniProt->TDL data, plus HGNC symbols).
TARGET_TDL = DATA / "examples" / "PharosTCRD_UniProt_Mapping_with_gene_names.csv"

OUT_CSV = DATA / "merged_features.csv"
OUT_LOG = DATA / "merging_log.log"

# Extra gnomAD constraint columns pulled from the same by-gene file.
GNOMAD_EXTRA = ["mis_z", "lof_z", "oe_mis", "num_coding_exons", "pNull",
                "exp_lof", "possible_lof", "cds_length", "gene_length"]

# The 12 protein-domain / target-family columns (dense 0/count flags).
DOMAIN_COLS = ["Kinase_domain", "GPCR_domain", "Ion_channel_domain",
               "Nuclear_hormone_receptor_domain", "Protease_domain",
               "Phosphodiesterase_domain", "Epigenetic_reader_writer_eraser_domain",
               "E3_ligase_RING_domain", "Transporter_SLC_ABC_domain",
               "Zinc_finger_TF_domain", "PPI_interface_domain", "TM_domain_count"]

# COSMIC census membership as dense binary flags.
COSMIC_COLS = ["is_cancer_census", "is_oncogene", "is_tsg"]

# Continuous genome-wide features that are outer-joined; missing -> 'N/A'.
FEATURES_NA = ["pLI", "Conservation", "dnds_ratios",
               "ActivityLinking_EnhancerNumber", "oe_lof_upper", *GNOMAD_EXTRA]
# Dense features left-joined onto the universe; missing -> 0 (a real absence).
DENSE_COLS = ["partner_count", *DOMAIN_COLS, *COSMIC_COLS]
TARGET_COL = "TDL_target"  # regression value 0-3 (Tdark..Tclin)
COLUMN_ORDER = ["gene", *FEATURES_NA, *DENSE_COLS, TARGET_COL]

# TDL enum -> ordinal regression value. '+' boosts collapse to base tier; Tgray->0.
TDL_TO_VALUE = {"Tdark": 0, "Tgray": 0, "Tbio": 1,
                "Tchem": 2, "Tchem+": 2, "Tclin": 3, "Tclin+": 3}

# --------------------------------------------------------------------------- #
# Logging to data/merging_log.log (+ stderr)                                   #
# --------------------------------------------------------------------------- #
_LOG = []


def log(msg: str = "") -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}" if msg else ""
    print(line)
    _LOG.append(line)


def section(title: str) -> None:
    log()
    log("=" * 78)
    log(title)
    log("=" * 78)


def norm(sym) -> str:
    if sym is None or (isinstance(sym, float) and np.isnan(sym)):
        return ""
    s = str(sym).strip().strip('"').upper()
    return "" if s in {"", "NA", "NAN", "NONE", "."} else s


# --------------------------------------------------------------------------- #
# Per-source readers -> (DataFrame keyed on 'gene', notes)                     #
# --------------------------------------------------------------------------- #
def _ensembl_to_symbol() -> dict:
    """ENSG -> HGNC symbol crosswalk from gnomad (priority) then dnds."""
    g = pd.read_csv(GNOMAD, sep="\t", usecols=["gene", "gene_id"])
    d = pd.read_csv(DNDS, usecols=["ensembl_gene_id", "external_gene_name"])
    xwalk: dict[str, str] = {}
    for eid, sym in zip(d["ensembl_gene_id"], d["external_gene_name"]):
        e, s = norm(eid), norm(sym)
        if e and s:
            xwalk.setdefault(e, s)
    # gnomad wins on conflict
    for eid, sym in zip(g["gene_id"], g["gene"]):
        e, s = norm(eid), norm(sym)
        if e and s:
            xwalk[e] = s
    return xwalk


def read_gnomad() -> pd.DataFrame:
    section("gnomAD LoF/constraint metrics  ·  pLI, oe_lof_upper + 9 extra columns")
    cols = ["gene", "pLI", "oe_lof_upper", *GNOMAD_EXTRA]
    g = pd.read_csv(GNOMAD, sep="\t", usecols=cols)
    log(f"source: {GNOMAD.name}  ({len(g):,} rows)")
    log(f"columns used: {', '.join(c for c in cols if c != 'gene')}")
    g["gene"] = g["gene"].map(norm)
    g = g[g["gene"] != ""]
    for c in cols[1:]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    # These metrics are per-transcript: for duplicate genes keep the most
    # LoF-constrained transcript (max pLI; tie-break lowest oe_lof_upper).
    dups = int((g["gene"].value_counts() > 1).sum())
    g = (g.sort_values(["pLI", "oe_lof_upper"], ascending=[False, True])
           .drop_duplicates("gene", keep="first"))
    log(f"key: gene  ·  unique genes: {len(g):,}  ({dups} genes had >1 transcript "
        f"-> kept max-pLI transcript)")
    for c in cols[1:]:
        log(f"   {c:<18} present for {g[c].notna().sum():,} genes")
    return g[cols]


def read_phastcons() -> pd.DataFrame:
    section("Feature 6  ·  phastCons100way conservation")
    c = pd.read_csv(PHASTCONS)
    log(f"source: {PHASTCONS.name}  ({len(c):,} rows)")
    c["gene"] = c["GeneSymbol"].map(norm)
    c["Conservation"] = pd.to_numeric(c["Conservation"], errors="coerce")
    c = c[c["gene"] != ""].dropna(subset=["Conservation"])
    dups = int((c["gene"].value_counts() > 1).sum())
    c = c.sort_values("Conservation").drop_duplicates("gene", keep="last")  # max
    log(f"key: GeneSymbol  ·  unique genes: {len(c):,}  ({dups} dup symbols -> kept max Conservation)")
    return c[["gene", "Conservation"]]


def read_dnds() -> pd.DataFrame:
    section("Feature 7  ·  human-mouse dN/dS ratios")
    d = pd.read_csv(DNDS, usecols=["external_gene_name", "dnds_ratios"])
    log(f"source: {DNDS.name}  ({len(d):,} rows)")
    d["gene"] = d["external_gene_name"].map(norm)
    d["dnds_ratios"] = pd.to_numeric(d["dnds_ratios"], errors="coerce")
    d = d[d["gene"] != ""]
    n_nan = int(d["dnds_ratios"].isna().sum())
    dups = int((d["gene"].value_counts() > 1).sum())
    # A gene can have several mouse orthologs -> average their dN/dS.
    d = d.groupby("gene", as_index=False)["dnds_ratios"].mean()
    log(f"key: external_gene_name  ·  unique genes: {len(d):,}  "
        f"({dups} genes had >1 ortholog -> mean; {n_nan:,} source rows had blank dN/dS)")
    log(f"   dnds_ratios present for {d['dnds_ratios'].notna().sum():,} genes")
    return d


def read_enhancer() -> pd.DataFrame:
    section("Feature 8  ·  ActivityLinking_EnhancerNumber (Ensembl-keyed)")
    e = pd.read_excel(ENHANCER, sheet_name="t2.txt",
                      usecols=["GeneSymbol", "ActivityLinking_EnhancerNumber"])
    log(f"source: {ENHANCER.name}  ({len(e):,} rows)")
    log("note: this file's 'GeneSymbol' column actually holds ENSEMBL gene IDs; "
        "mapping ENSG -> HGNC symbol via gnomad+dnds crosswalk")
    xwalk = _ensembl_to_symbol()
    log(f"   crosswalk size: {len(xwalk):,} ENSG->symbol pairs")
    e["ensg"] = e["GeneSymbol"].map(norm)
    e["gene"] = e["ensg"].map(xwalk).map(lambda s: norm(s) if s else "")
    mapped = int((e["gene"] != "").sum())
    log(f"   mapped {mapped:,}/{len(e):,} rows to a symbol "
        f"({len(e) - mapped:,} ENSG unmapped -> excluded)")
    e = e[e["gene"] != ""].copy()
    e["ActivityLinking_EnhancerNumber"] = pd.to_numeric(
        e["ActivityLinking_EnhancerNumber"], errors="coerce")
    dups = int((e["gene"].value_counts() > 1).sum())
    e = e.groupby("gene", as_index=False)["ActivityLinking_EnhancerNumber"].mean()
    log(f"key: mapped symbol  ·  unique genes: {len(e):,}  ({dups} symbols had >1 ENSG -> mean)")
    return e


def read_synlethal() -> pd.DataFrame:
    section("Feature 10  ·  synthetic-lethal partner_count  (missing -> 0)")
    s = pd.read_csv(SYNLETHAL)
    log(f"source: {SYNLETHAL.name}  ({len(s):,} rows)")
    s["gene"] = s["gene"].map(norm)
    s["partner_count"] = pd.to_numeric(s["partner_count"], errors="coerce")
    s = s[s["gene"] != ""].groupby("gene", as_index=False)["partner_count"].max()
    log(f"key: gene  ·  unique genes: {len(s):,}")
    return s


def read_domains() -> pd.DataFrame:
    section("Protein-domain / target-family flags  ·  the 'druggable genome'")
    d = pd.read_csv(PROTEIN_DOMAINS)
    d = d.rename(columns={"Gene": "gene"})
    log(f"source: {PROTEIN_DOMAINS.name}  ({len(d):,} rows)")
    log(f"columns: {', '.join(DOMAIN_COLS)}")
    d["gene"] = d["gene"].map(norm)
    d = d[d["gene"] != ""]
    for c in DOMAIN_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    dups = int((d["gene"].value_counts() > 1).sum())
    # One row per gene; if a gene appears twice keep the max flag/count per column.
    d = d.groupby("gene", as_index=False)[DOMAIN_COLS].max()
    log(f"key: gene  ·  unique genes: {len(d):,}  ({dups} dup symbols -> max per column)")
    log("   genes with >=1 druggable-family domain: "
        f"{int((d[DOMAIN_COLS].drop(columns=['TM_domain_count']).sum(axis=1) > 0).sum()):,}")
    return d[["gene", *DOMAIN_COLS]]


def read_cosmic() -> pd.DataFrame:
    section("COSMIC Cancer Gene Census  ·  dense binary flags")
    c = pd.read_csv(COSMIC_CGC, sep="\t")
    log(f"source: {COSMIC_CGC.name}  ({len(c):,} census genes)")
    c["gene"] = c["GENE_SYMBOL"].map(norm)
    c = c[c["gene"] != ""]
    role = c["ROLE_IN_CANCER"].fillna("").astype(str)
    c["is_cancer_census"] = 1
    c["is_oncogene"] = role.str.contains("oncogene", case=False).astype(int)
    c["is_tsg"] = role.str.contains("TSG", case=False).astype(int)
    c = c.groupby("gene", as_index=False)[COSMIC_COLS].max()
    log(f"key: GENE_SYMBOL  ·  census genes: {len(c):,}  "
        f"(oncogene={int(c['is_oncogene'].sum())}, TSG={int(c['is_tsg'].sum())})")
    log("   encoded as DENSE 0/1 flags — every non-census gene gets 0, not N/A")
    return c[["gene", *COSMIC_COLS]]


def read_target() -> pd.DataFrame:
    section("Target  ·  TCRD Target Development Level -> regression value 0-3")
    log("source: data/target_output.md -> TCRD PharosTCRD_UniProt_Mapping")
    log(f"        keyed via gene-name-enriched copy: {TARGET_TDL.name}")
    log("encoding (regression, not classification): Tdark=0, Tbio=1, Tchem=2, Tclin=3")
    t = pd.read_csv(TARGET_TDL)
    log(f"rows: {len(t):,}")
    t["gene"] = t["gene_names"].map(norm)
    t["tdl_raw"] = t["TDL"].astype(str).str.strip().str.strip('"')
    t[TARGET_COL] = t["tdl_raw"].map(TDL_TO_VALUE)
    unmapped = sorted(set(t.loc[t[TARGET_COL].isna() & (t["gene"] != ""), "tdl_raw"]))
    if unmapped:
        log(f"note: TDL values with no mapping (ignored): {unmapped}")
    t = t[(t["gene"] != "") & t[TARGET_COL].notna()].copy()
    t[TARGET_COL] = t[TARGET_COL].astype(int)
    # A gene may map to several UniProt targets -> take the most developed tier.
    dups = int((t["gene"].value_counts() > 1).sum())
    t = t.sort_values(TARGET_COL).drop_duplicates("gene", keep="last")
    dist = t[TARGET_COL].value_counts().sort_index().to_dict()
    log(f"key: gene_names  ·  labelled genes: {len(t):,}  "
        f"({dups} genes had >1 target -> highest tier)")
    log(f"target distribution (value: n_genes): {dist}")
    return t[["gene", TARGET_COL]]


# --------------------------------------------------------------------------- #
# Merge                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    log("MERGE OF THE AGREED FEATURES  (data/features_we_agree 1.md)")
    log(f"run: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("policy: continuous genome-wide features outer-joined (missing -> 'N/A'); "
        "dense features (partner_count / domains / COSMIC flags) left-joined "
        "(missing -> 0); values kept RAW.")
    log("NOTE: COSMIC is included as DENSE 0/1 census-membership flags "
        "(is_cancer_census/is_oncogene/is_tsg), not as its sparse raw fields.")

    gnomad = read_gnomad()
    phast = read_phastcons()
    dnds = read_dnds()
    enh = read_enhancer()
    syn = read_synlethal()
    domains = read_domains()
    cosmic = read_cosmic()
    target = read_target()

    section("Outer join of the genome-wide features (row universe = union of their genes)")
    frames = [gnomad, phast, dnds, enh]
    universe = sorted(set().union(*[set(f["gene"]) for f in frames]))
    merged = pd.DataFrame({"gene": universe})
    for f in frames:
        merged = merged.merge(f, on="gene", how="left")
    for f, n in [("gnomad", len(gnomad)), ("phastCons", len(phast)),
                 ("dnds", len(dnds)), ("enhancer", len(enh))]:
        log(f"   {f:<10} contributed {n:,} genes")
    log(f"-> union universe (genome-wide features): {len(merged):,} genes")

    section("Left join of the dense features (partner_count, domains, COSMIC flags)")
    for name, frame, cols in [("synthetic-lethal", syn, ["partner_count"]),
                              ("protein-domain", domains, DOMAIN_COLS),
                              ("COSMIC census", cosmic, COSMIC_COLS)]:
        merged = merged.merge(frame, on="gene", how="left")
        matched = int(merged[cols[0]].notna().sum())
        log(f"   {name:<16} matched {matched:,}/{len(merged):,} genes; "
            f"remaining {len(merged) - matched:,} -> 0")
    # Every dense column: missing means a real absence -> 0.
    for c in DENSE_COLS:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0)
        merged[c] = merged[c].map(lambda x: int(x) if float(x).is_integer() else x)

    section("Left join of the target (TDL_target, regression 0-3)")
    merged = merged.merge(target, on="gene", how="left")
    labelled = int(merged[TARGET_COL].notna().sum())
    log(f"target matched for {labelled:,}/{len(merged):,} genes "
        f"({labelled/len(merged)*100:.1f}% coverage); "
        f"{len(merged) - labelled:,} unlabelled genes -> 'N/A'")
    dist = merged[TARGET_COL].dropna().astype(int).value_counts().sort_index().to_dict()
    log(f"target distribution over the merged table (value: n_genes): {dist}")
    merged[TARGET_COL] = merged[TARGET_COL].map(
        lambda x: "N/A" if pd.isna(x) else int(x))

    # Missing genome-wide features -> literal 'N/A' (partner_count already
    # 0-filled; TDL_target already N/A-filled above).
    merged = merged[COLUMN_ORDER]
    merged[FEATURES_NA] = merged[FEATURES_NA].where(merged[FEATURES_NA].notna(), "N/A")

    section("Final merged table")
    log(f"shape: {merged.shape[0]:,} genes x {merged.shape[1]} columns")
    log("per-column coverage (non-'N/A' / non-zero):")
    for col in FEATURES_NA:
        present = int((merged[col] != "N/A").sum())
        log(f"   {col:<32} {present:6,d} / {len(merged):,}  ({present/len(merged)*100:5.1f}%)")
    for col in DENSE_COLS:
        nz = int((pd.to_numeric(merged[col], errors="coerce") != 0).sum())
        log(f"   {col:<32} {nz:6,d} / {len(merged):,}  ({nz/len(merged)*100:5.1f}%) non-zero")
    lab = int((merged[TARGET_COL] != "N/A").sum())
    log(f"   {TARGET_COL + ' (0-3 regression)':<32} {lab:6,d} / {len(merged):,}  "
        f"({lab/len(merged)*100:5.1f}%) labelled")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_CSV, index=False)
    log()
    log(f"WROTE: {OUT_CSV}")
    OUT_LOG.write_text("\n".join(_LOG) + "\n")
    print(f"\nWROTE: {OUT_CSV}\nWROTE: {OUT_LOG}")


if __name__ == "__main__":
    main()
