"""Readers for the real reference data.

Every reader returns a per-gene table keyed on the normalised HGNC symbol. All
of the files used here are small enough to load whole (the multi-GB COSMIC CNA /
Non-Coding scans of the previous pipeline are no longer needed — the agreed
feature set only uses the Cancer Gene Census TSV).
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config
from .utils import log, normalise_symbol


# --------------------------------------------------------------------------- #
# 1. Conservation — gene-level phastCons (direct symbol join, already 0-1)     #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_conservation() -> pd.DataFrame:
    """symbol -> conservation_score (mean phastCons over the gene, 0-1)."""
    path = config.CONSERVATION_FILE
    if not path.exists():
        log(f"WARNING: conservation file not found at {path}")
        return pd.DataFrame(columns=["gene", "conservation_score"])
    df = pd.read_csv(path)
    df["gene"] = df["GeneSymbol"].map(normalise_symbol)
    df["conservation_score"] = pd.to_numeric(df["Conservation"], errors="coerce").clip(0, 1)
    df = df[df["gene"] != ""].dropna(subset=["conservation_score"])
    # A handful of symbols repeat; keep the highest-conservation record.
    df = df.sort_values("conservation_score").drop_duplicates("gene", keep="last")
    log(f"Loaded conservation: {len(df):,} genes (phastCons100way)")
    return df[["gene", "conservation_score"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. COSMIC Cancer Gene Census — the agreed CGC fields                          #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_cgc() -> pd.DataFrame:
    """symbol -> agreed CGC-derived features (one row per census gene).

    Agreed fields (data/features_we_agree.md): TIER, ROLE_IN_CANCER,
    TRANSLOCATION_PARTNER, SOMATIC (+ TUMOUR_TYPES_SOMATIC for the tumour count).
    """
    path = config.COSMIC_CGC_FILE
    if not path.exists():
        log(f"WARNING: COSMIC CGC file not found at {path}")
        return pd.DataFrame(columns=["gene"])

    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    rows = []
    for _, r in raw.iterrows():
        gene = normalise_symbol(r.get("GENE_SYMBOL", ""))
        if not gene:
            continue
        role = (r.get("ROLE_IN_CANCER", "") or "").lower()
        tier_raw = (r.get("TIER", "") or "").strip()
        try:
            tier = int(float(tier_raw)) if tier_raw else 0
        except ValueError:
            tier = 0
        tumours = [t for t in (r.get("TUMOUR_TYPES_SOMATIC", "") or "").split(",") if t.strip()]
        rows.append({
            "gene": gene,
            "cgc_tier": tier,
            "is_oncogene": int("oncogene" in role),
            "is_tsg": int("tsg" in role),
            "is_fusion": int("fusion" in role),
            "has_translocation_partner": int(bool((r.get("TRANSLOCATION_PARTNER", "") or "").strip())),
            "somatic_flag": int((r.get("SOMATIC", "") or "").strip().lower() == "y"),
            "n_tumour_types": len(tumours),
        })
    df = pd.DataFrame(rows).drop_duplicates("gene", keep="first")
    log(f"Loaded COSMIC CGC: {len(df):,} census genes")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Synthetic-lethal partner counts (SynLethDB-derived)                       #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_synlethal() -> pd.DataFrame:
    """symbol -> partner_count (number of synthetic-lethal partners)."""
    path = config.SYNLETHAL_FILE
    if not path.exists():
        log(f"WARNING: synthetic-lethal file not found at {path}")
        return pd.DataFrame(columns=["gene", "sl_partner_count"])
    df = pd.read_csv(path)
    df["gene"] = df["gene"].map(normalise_symbol)
    df["sl_partner_count"] = pd.to_numeric(df["partner_count"], errors="coerce").fillna(0)
    df = df[df["gene"] != ""].groupby("gene", as_index=False)["sl_partner_count"].max()
    log(f"Loaded synthetic-lethal partners: {len(df):,} genes")
    return df


# --------------------------------------------------------------------------- #
# 4. Labels — TCRD Target Development Level                                     #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_tdl_labels() -> pd.DataFrame:
    """symbol -> tdl_label (0..3) and raw TDL string, from TCRD/Pharos.

    When a gene maps to several UniProt targets with different TDLs, the most
    developed (highest) tier wins — the actionability of the gene as a target.
    """
    path = config.TCRD_TDL_FILE
    if not path.exists():
        raise FileNotFoundError(f"TCRD TDL label file not found at {path}")
    df = pd.read_csv(path)
    df["gene"] = df["gene_names"].map(normalise_symbol)
    df["tdl_raw"] = df["TDL"].astype(str).str.strip().str.strip('"')
    df[config.LABEL_COLUMN] = df["tdl_raw"].map(config.TDL_TO_LABEL)
    df = df[(df["gene"] != "") & df[config.LABEL_COLUMN].notna()].copy()
    df[config.LABEL_COLUMN] = df[config.LABEL_COLUMN].astype(int)
    # Highest tier per gene.
    df = df.sort_values(config.LABEL_COLUMN).drop_duplicates("gene", keep="last")
    df["tdl_raw"] = df[config.LABEL_COLUMN].map(config.LABEL_TO_TDL)
    log(f"Loaded TCRD TDL labels: {len(df):,} genes "
        f"(dist: {df[config.LABEL_COLUMN].value_counts().sort_index().to_dict()})")
    return df[["gene", "tdl_raw", config.LABEL_COLUMN]].reset_index(drop=True)
