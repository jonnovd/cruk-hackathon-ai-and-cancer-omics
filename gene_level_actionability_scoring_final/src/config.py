"""Configuration for the gene-level actionability scoring pipeline.

This pipeline learns a gene's **Target Development Level (TDL)** — the
TCRD/IDG druggability tier — from independent, real reference data:

    label  y ∈ {0,1,2,3}   TCRD TDL   data/Target_Central_Resource_Database/
                                       (PharosTCRD_UniProt_Mapping, gene names)
    features                conservation  data/conservation/*_gene_phastcons.csv
                            COSMIC CGC     data/cosmic/Cosmic_CancerGeneCensus_*.tsv
                            synthetic-leth data/numSyntheticLethalPartners/synlethality.csv

The **feature set is exactly the one agreed in** ``data/features_we_agree.md``
(conservation + the four COSMIC CGC fields TIER / ROLE_IN_CANCER /
TRANSLOCATION_PARTNER / SOMATIC), plus one extra real signal — the count of
synthetic-lethal partners. The **label comes from a different source (TCRD)**,
so the problem is not circular: none of the features encode the TDL directly.

See ``data/mapping_table.md`` for the full source-to-field provenance.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MODEL_ROOT = PROJECT_ROOT / "models"
LOG_DIR = OUTPUT_ROOT / "logs"
FIGURE_DIR = OUTPUT_ROOT / "figures"

# --- feature sources (real data) ------------------------------------------- #
CONSERVATION_FILE = DATA_ROOT / "conservation" / "phastCons100way.UCSC.hg38_gene_phastcons.csv"
COSMIC_CGC_FILE = DATA_ROOT / "cosmic" / "Cosmic_CancerGeneCensus_v101_GRCh38.tsv"
SYNLETHAL_FILE = DATA_ROOT / "numSyntheticLethalPartners" / "synlethality.csv"

# --- label source (TCRD / Pharos) ------------------------------------------ #
# Flat mapping (UniProt -> Pharos target -> TDL) enriched with HGNC gene names,
# shipped alongside TCRD; avoids loading the 7.9 GB MySQL dump for the label.
TCRD_TDL_FILE = DATA_ROOT / "examples" / "PharosTCRD_UniProt_Mapping_with_gene_names.csv"

# --------------------------------------------------------------------------- #
# Label: TCRD Target Development Level -> ordinal tier                          #
# --------------------------------------------------------------------------- #
LABEL_COLUMN = "tdl_label"

# TDL enum -> 0..3 (see data/mapping_table.md §1 "Druggability label").
# The curated "+" boosts collapse onto their base tier; Tgray -> Tdark.
TDL_TO_LABEL = {
    "Tdark": 0, "Tgray": 0,
    "Tbio": 1,
    "Tchem": 2, "Tchem+": 2,
    "Tclin": 3, "Tclin+": 3,
}
LABEL_TO_TDL = {0: "Tdark", 1: "Tbio", 2: "Tchem", 3: "Tclin"}
LABEL_NAMES = {
    0: "Tdark (understudied)",
    1: "Tbio (biology known)",
    2: "Tchem (small-molecule)",
    3: "Tclin (approved drug)",
}
N_CLASSES = 4

# --------------------------------------------------------------------------- #
# Column schema                                                                #
# --------------------------------------------------------------------------- #
ID_COLUMN = "gene"  # HGNC human gene symbol — the single join key everywhere

# The agreed feature set (data/features_we_agree.md) + one extra real signal.
# All features are on a 0-1 scale so the merged table is directly comparable.
NUMERIC_FEATURES = [
    # --- conservation (phastCons 100-way, gene-level, direct join) ---
    "conservation_score",          # mean phastCons over the gene (already 0-1)
    # --- COSMIC Cancer Gene Census ---
    "cosmic_cgc_flag",             # gene is a curated CGC driver (0/1)
    "cgc_tier_score",              # TIER 1 -> 1.0, TIER 2 -> 0.5, else 0
    "is_oncogene",                 # ROLE_IN_CANCER contains "oncogene" (0/1)
    "is_tsg",                      # ROLE_IN_CANCER contains "TSG" (0/1)
    "is_fusion",                   # ROLE_IN_CANCER contains "fusion" (0/1)
    "has_translocation_partner",   # TRANSLOCATION_PARTNER is non-empty (0/1)
    "somatic_flag",                # SOMATIC == y (0/1)
    "n_tumour_types_score",        # log-normalised #somatic tumour types
    # --- synthetic lethality (SynLethDB-derived partner counts) ---
    "synthetic_lethal_score",      # log-normalised #synthetic-lethal partners
]

# Provenance shown in reports / README — feature -> (source, agreed?).
FEATURE_PROVENANCE = {
    "conservation_score":        ("phastCons100way (gene-level)", True),
    "cosmic_cgc_flag":           ("COSMIC CGC membership", True),
    "cgc_tier_score":            ("COSMIC CGC TIER", True),
    "is_oncogene":               ("COSMIC CGC ROLE_IN_CANCER", True),
    "is_tsg":                    ("COSMIC CGC ROLE_IN_CANCER", True),
    "is_fusion":                 ("COSMIC CGC ROLE_IN_CANCER", True),
    "has_translocation_partner": ("COSMIC CGC TRANSLOCATION_PARTNER", True),
    "somatic_flag":              ("COSMIC CGC SOMATIC", True),
    "n_tumour_types_score":      ("COSMIC CGC TUMOUR_TYPES_SOMATIC", True),
    "synthetic_lethal_score":    ("numSyntheticLethalPartners/synlethality.csv", False),
}

# Normalisation caps for log-count features: log1p(count) / log1p(cap).
BURDEN_CAP = {
    "n_tumour_types_score": 15.0,     # #somatic tumour types listed in CGC
    "synthetic_lethal_score": 200.0,  # #synthetic-lethal partners (heavy-tailed)
}

# --------------------------------------------------------------------------- #
# Model hyper-parameters (LightGBM multiclass)                                 #
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
CV_FOLDS = 5

LGBM_PARAMS = dict(
    objective="multiclass",
    num_class=N_CLASSES,
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.85,
    reg_lambda=1.0,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=-1,
)
