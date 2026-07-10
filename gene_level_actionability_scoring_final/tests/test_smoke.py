"""Smoke tests for the real-data TDL actionability pipeline.

These exercise the real joins against the small reference files (phastCons, CGC,
synthetic-lethal, TCRD TDL mapping) without training a model, so they run fast.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config, sources
from src.features import build_feature_frame

CANDIDATES = Path("data/examples/example_gene_candidates.csv")


def test_tdl_labels_are_ordinal_0_to_3():
    labels = sources.load_tdl_labels()
    assert set(labels[config.LABEL_COLUMN].unique()) == {0, 1, 2, 3}
    assert labels["gene"].is_unique


def test_build_feature_frame_emits_full_numeric_schema():
    raw = pd.read_csv(CANDIDATES)
    out = build_feature_frame(raw)
    for col in [config.ID_COLUMN, *config.NUMERIC_FEATURES]:
        assert col in out.columns, f"missing feature column {col}"
    assert len(out) == len(raw)
    # Pre-existing synthetic feature columns are replaced by derived values.
    assert out["cosmic_cgc_flag"].isin([0.0, 1.0]).all()


def test_cosmic_and_conservation_match_real_sources():
    raw = pd.DataFrame({"gene": ["BRAF", "TP53", "TOTALLY_NOT_A_GENE"]})
    out = build_feature_frame(raw).set_index("gene")
    assert out.loc["BRAF", "cosmic_cgc_flag"] == 1.0
    assert out.loc["TP53", "cosmic_cgc_flag"] == 1.0
    assert out.loc["TOTALLY_NOT_A_GENE", "cosmic_cgc_flag"] == 0.0
    assert 0.0 <= out.loc["BRAF", "conservation_score"] <= 1.0
    assert np.isnan(out.loc["TOTALLY_NOT_A_GENE", "conservation_score"])


def test_all_numeric_features_are_bounded_0_1():
    raw = pd.read_csv(CANDIDATES)
    out = build_feature_frame(raw)
    for col in config.NUMERIC_FEATURES:
        vals = out[col].dropna()
        assert (vals >= 0).all() and (vals <= 1).all(), f"{col} out of [0,1]"


def test_binary_flag_features_are_binary():
    raw = pd.read_csv(CANDIDATES)
    out = build_feature_frame(raw)
    for flag in ("cosmic_cgc_flag", "is_oncogene", "is_tsg", "is_fusion",
                 "has_translocation_partner", "somatic_flag"):
        assert set(out[flag].dropna().unique()) <= {0.0, 1.0}
