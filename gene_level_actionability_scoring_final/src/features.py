"""Assemble the real per-gene feature frame from the reference sources.

``build_feature_frame`` takes any table with a ``gene`` column (HGNC symbol) and
left-joins every agreed feature onto it. Genes absent from a source get a
principled default: 0 for the COSMIC/CGC and synthetic-lethal *membership/count*
signals (absence is genuine evidence of "not a census driver / no known SL
partner"), and NaN for ``conservation_score`` only when phastCons truly lacks the
gene (imputed downstream).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, sources
from .utils import log, normalise_symbol, log_norm


def build_feature_frame(genes_df: pd.DataFrame) -> pd.DataFrame:
    """Return ``genes_df`` (with a ``gene`` column) + all NUMERIC_FEATURES."""
    df = genes_df.copy().reset_index(drop=True)
    if config.ID_COLUMN not in df.columns:
        raise ValueError(f"Input must contain a '{config.ID_COLUMN}' column.")
    df[config.ID_COLUMN] = df[config.ID_COLUMN].map(normalise_symbol)

    # Features are always derived from the reference data. Drop any pre-existing
    # feature columns (e.g. synthetic placeholders in the example CSVs) plus the
    # raw source columns we merge in, so joins never collide.
    _reserved = set(config.NUMERIC_FEATURES) | {
        "cgc_tier", "n_tumour_types", "sl_partner_count", "Conservation", "GeneSymbol",
    }
    df = df.drop(columns=[c for c in df.columns if c in _reserved], errors="ignore")

    cons = sources.load_conservation()
    cgc = sources.load_cgc()
    syn = sources.load_synlethal()

    out = df.merge(cons, on="gene", how="left")
    out = out.merge(cgc, on="gene", how="left")
    out = out.merge(syn, on="gene", how="left")

    # --- COSMIC CGC membership: absence is a real 0, not missing ---
    out["cosmic_cgc_flag"] = out["cgc_tier"].notna().astype(float)
    out["cgc_tier_score"] = out["cgc_tier"].map({1: 1.0, 2: 0.5}).fillna(0.0)
    for col in ("is_oncogene", "is_tsg", "is_fusion",
                "has_translocation_partner", "somatic_flag"):
        out[col] = out[col].fillna(0).astype(float)
    out["n_tumour_types_score"] = (
        out["n_tumour_types"].fillna(0)
        .map(lambda n: log_norm(n, config.BURDEN_CAP["n_tumour_types_score"]))
    )

    # --- synthetic-lethal partner count: absence is a real 0 ---
    out["synthetic_lethal_score"] = (
        out["sl_partner_count"].fillna(0)
        .map(lambda n: log_norm(n, config.BURDEN_CAP["synthetic_lethal_score"]))
    )

    # --- conservation stays NaN when phastCons genuinely lacks the gene ---
    out["conservation_score"] = pd.to_numeric(out["conservation_score"], errors="coerce")

    # Guarantee schema + column order.
    for col in config.NUMERIC_FEATURES:
        if col not in out.columns:
            out[col] = np.nan
    keep = [c for c in df.columns if c not in config.NUMERIC_FEATURES] + config.NUMERIC_FEATURES
    out = out[keep]

    _log_coverage(out)
    return out


def _log_coverage(out: pd.DataFrame) -> None:
    n = len(out)
    parts = [
        f"conservation present={int(out['conservation_score'].notna().sum())}/{n}",
        f"in CGC={int(out['cosmic_cgc_flag'].sum())}/{n}",
        f"has SL partners={int((out['synthetic_lethal_score'] > 0).sum())}/{n}",
    ]
    log("Feature coverage: " + ", ".join(parts))
