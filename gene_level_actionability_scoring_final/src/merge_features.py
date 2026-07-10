"""Merge the 10 agreed features (data/features_we_agree 1.md) into ONE table.

One row per HGNC gene symbol. Features 1-9 are outer-joined so the row universe
is the union of every gene appearing in any of those nine sources; where a gene
is absent from a source its value is the literal string ``N/A``. Feature 10
(``partner_count``) is then left-joined onto that universe, and genes with no
synthetic-lethal record get ``0`` (a genuine "no known partners"), not N/A.

Values are kept **raw** (as they appear in each source) — no scaling/encoding.

Feature -> source (see data/features_we_agree 1.md):
   1 TIER                            COSMIC Cancer Gene Census
   2 ROLE_IN_CANCER                  COSMIC Cancer Gene Census
   3 TRANSLOCATION_PARTNER           COSMIC Cancer Gene Census
   4 SOMATIC                         COSMIC Cancer Gene Census
   5 pLI                             gnomad.v2.1.1.lof_metrics.by_gene.txt
   6 Conservation                    phastCons100way.UCSC.hg38_gene_phastcons.csv
   7 dnds_ratios                     human_mouse_dnds_ratios.csv
   8 ActivityLinking_EnhancerNumber  1-s2.0-S0002929720300124-mmc2.xlsx (Ensembl-keyed)
   9 oe_lof_upper                    gnomad.v2.1.1.lof_metrics.by_gene.txt
  10 partner_count                   numSyntheticLethalPartners/synlethality.csv

Target (data/target_output.md), appended as the last column:
   TDL_target   TCRD Target Development Level as a REGRESSION value 0-3
                (Tdark=0, Tbio=1, Tchem=2, Tclin=3); unlabelled genes -> 'N/A'.

Outputs:
   data/merged_features.csv   (features 1-10 + TDL_target)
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
COSMIC_CGC = DATA / "cosmic" / "Cosmic_CancerGeneCensus_v101_GRCh38.tsv"
GNOMAD = EX / "gnomad.v2.1.1.lof_metrics.by_gene.txt"
PHASTCONS = EX / "phastCons100way.UCSC.hg38_gene_phastcons.csv"
DNDS = EX / "human_mouse_dnds_ratios.csv"
ENHANCER = EX / "1-s2.0-S0002929720300124-mmc2.xlsx"
SYNLETHAL = DATA / "numSyntheticLethalPartners" / "synlethality.csv"

# Target (data/target_output.md): TCRD Target Development Level. The referenced
# PharosTCRD_UniProt_Mapping.tsv is UniProt-keyed with no gene column, so we key
# through its gene-name-enriched copy (same UniProt->TDL data, plus HGNC symbols).
TARGET_TDL = DATA / "examples" / "PharosTCRD_UniProt_Mapping_with_gene_names.csv"

OUT_CSV = DATA / "merged_features.csv"
OUT_LOG = DATA / "merging_log.log"

FEATURES_1_9 = ["TIER", "ROLE_IN_CANCER", "TRANSLOCATION_PARTNER", "SOMATIC",
                "pLI", "Conservation", "dnds_ratios",
                "ActivityLinking_EnhancerNumber", "oe_lof_upper"]
TARGET_COL = "TDL_target"  # regression value 0-3 (Tdark..Tclin)
COLUMN_ORDER = ["gene", *FEATURES_1_9, "partner_count", TARGET_COL]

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
def read_cosmic() -> pd.DataFrame:
    section("Features 1-4  ·  COSMIC Cancer Gene Census")
    df = pd.read_csv(COSMIC_CGC, sep="\t", dtype=str, keep_default_na=False)
    log(f"source: {COSMIC_CGC.name}  ({len(df):,} rows)")
    df["gene"] = df["GENE_SYMBOL"].map(norm)
    df = df[df["gene"] != ""]
    out = df[["gene", "TIER", "ROLE_IN_CANCER", "TRANSLOCATION_PARTNER", "SOMATIC"]].copy()
    # Empty strings in the source are true absences -> treat as missing (NaN now).
    out = out.replace("", np.nan)
    before = len(out)
    out = out.drop_duplicates("gene", keep="first")
    log(f"key: GENE_SYMBOL  ·  unique genes: {len(out):,}  (dropped {before - len(out)} dup rows, kept first)")
    for col in ["TIER", "ROLE_IN_CANCER", "TRANSLOCATION_PARTNER", "SOMATIC"]:
        log(f"   {col:<24} present for {out[col].notna().sum():,} genes")
    return out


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
    section("Features 5 & 9  ·  gnomad LoF metrics (pLI, oe_lof_upper)")
    g = pd.read_csv(GNOMAD, sep="\t", usecols=["gene", "pLI", "oe_lof_upper"])
    log(f"source: {GNOMAD.name}  ({len(g):,} rows)")
    g["gene"] = g["gene"].map(norm)
    g = g[g["gene"] != ""]
    # pLI & oe_lof_upper are a transcript pair: for duplicate genes keep the most
    # LoF-constrained transcript (max pLI; tie-break lowest oe_lof_upper).
    dups = int((g["gene"].value_counts() > 1).sum())
    g = (g.sort_values(["pLI", "oe_lof_upper"], ascending=[False, True])
           .drop_duplicates("gene", keep="first"))
    log(f"key: gene  ·  unique genes: {len(g):,}  ({dups} genes had >1 transcript "
        f"-> kept max-pLI transcript)")
    log(f"   pLI          present for {g['pLI'].notna().sum():,} genes")
    log(f"   oe_lof_upper present for {g['oe_lof_upper'].notna().sum():,} genes")
    return g[["gene", "pLI", "oe_lof_upper"]]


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
    log("MERGE OF THE 10 AGREED FEATURES  (data/features_we_agree 1.md)")
    log(f"run: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("policy: features 1-9 outer-joined (missing -> 'N/A'); "
        "feature 10 left-joined (missing -> 0); values kept RAW.")

    cosmic = read_cosmic()
    gnomad = read_gnomad()
    phast = read_phastcons()
    dnds = read_dnds()
    enh = read_enhancer()
    syn = read_synlethal()
    target = read_target()

    section("Outer join of features 1-9 (row universe = union of their genes)")
    frames = [cosmic, gnomad, phast, dnds, enh]
    universe = sorted(set().union(*[set(f["gene"]) for f in frames]))
    merged = pd.DataFrame({"gene": universe})
    for f in frames:
        merged = merged.merge(f, on="gene", how="left")
    for f, n in [("COSMIC", len(cosmic)), ("gnomad", len(gnomad)), ("phastCons", len(phast)),
                 ("dnds", len(dnds)), ("enhancer", len(enh))]:
        log(f"   {f:<10} contributed {n:,} genes")
    log(f"-> union universe (features 1-9): {len(merged):,} genes")

    section("Left join of feature 10 (partner_count)")
    merged = merged.merge(syn, on="gene", how="left")
    matched = int(merged["partner_count"].notna().sum())
    log(f"   partner_count matched for {matched:,}/{len(merged):,} genes; "
        f"remaining {len(merged) - matched:,} set to 0")
    merged["partner_count"] = merged["partner_count"].fillna(0)
    merged["partner_count"] = merged["partner_count"].map(
        lambda x: int(x) if float(x).is_integer() else x)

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

    # Missing in features 1-9 -> literal 'N/A' (partner_count already 0-filled;
    # TDL_target already N/A-filled above).
    merged = merged[COLUMN_ORDER]
    merged[FEATURES_1_9] = merged[FEATURES_1_9].where(merged[FEATURES_1_9].notna(), "N/A")

    section("Final merged table")
    log(f"shape: {merged.shape[0]:,} genes x {merged.shape[1]} columns")
    log("per-column coverage (non-'N/A' / non-zero):")
    for col in FEATURES_1_9:
        present = int((merged[col] != "N/A").sum())
        log(f"   {col:<32} {present:6,d} / {len(merged):,}  ({present/len(merged)*100:5.1f}%)")
    nz = int((merged["partner_count"] != 0).sum())
    log(f"   {'partner_count':<32} {nz:6,d} / {len(merged):,}  ({nz/len(merged)*100:5.1f}%) non-zero")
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
