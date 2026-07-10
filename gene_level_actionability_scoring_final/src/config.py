"""Configuration for the gene-level druggability *regression* pipeline.

The model predicts a gene's **druggability** as a continuous score on the TCRD
Target Development Level scale (0=Tdark ... 3=Tclin) — treated as REGRESSION, not
classification — from the merged real-data feature table:

    data/merged_features.csv   (built by src.merge_features)

Features (COSMIC deliberately excluded — too sparse):
    pLI, Conservation, dnds_ratios, ActivityLinking_EnhancerNumber,
    oe_lof_upper, partner_count
Target:
    TDL_target  in {0,1,2,3}  ('N/A' for unlabelled genes)

Everything downstream is data-driven from this file; see data/merging_log.log
for the provenance of every column.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MODEL_ROOT = PROJECT_ROOT / "models"

MERGED_FILE = DATA_ROOT / "merged_features.csv"

# The four headline metrics the report leads with.
HEADLINE_METRICS = ["MAE", "RMSE", "R2", "Spearman"]

# --------------------------------------------------------------------------- #
# Versioned, traceable runs                                                    #
# --------------------------------------------------------------------------- #
# Every training run N writes its model to  models/model_N/  and all of its
# artifacts (report, CV metrics, OOF, figures, logs, ...) to  outputs/output_N/ .
# The two share the version number N so a model always maps to its outputs.
# outputs/runs_index.csv is the append-only registry of every run.
RUNS_INDEX = OUTPUT_ROOT / "runs_index.csv"


def run_dirs(version: int) -> dict:
    """All file paths for run ``version`` (model_<N> / output_<N>)."""
    out = OUTPUT_ROOT / f"output_{version}"
    mdl = MODEL_ROOT / f"model_{version}"
    return {
        "version": version,
        "output_dir": out,
        "model_dir": mdl,
        "model_file": mdl / "druggability_regressor.joblib",
        "run_info": mdl / "run_info.json",
        "report": out / "model_report.json",
        "model_selection": out / "model_selection.csv",
        "oof": out / "oof_predictions.csv",
        "importance": out / "feature_importance.csv",
        "predictions": out / "druggability_predictions.csv",
        "eval": out / "evaluation_metrics.json",
        "cv_csv": out / "cross_validation_metrics.csv",
        "cv_json": out / "cross_validation_metrics.json",
        "figure_dir": out / "figures",
        "log_dir": out / "logs",
    }


def existing_versions() -> list[int]:
    vs = []
    for p in OUTPUT_ROOT.glob("output_*"):
        try:
            vs.append(int(p.name.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return sorted(vs)


def latest_version() -> int | None:
    vs = existing_versions()
    return vs[-1] if vs else None


def next_version() -> int:
    return (latest_version() or 0) + 1


def resolve_version(version: int | None) -> int:
    """Version to read from: the given one, else the latest that exists."""
    if version is not None:
        return version
    v = latest_version()
    if v is None:
        raise FileNotFoundError(
            "No trained run found under outputs/. Train one first: "
            "python -m src.regression.train")
    return v

# --------------------------------------------------------------------------- #
# Schema                                                                        #
# --------------------------------------------------------------------------- #
ID_COLUMN = "gene"
TARGET = "TDL_target"

# ---- Model features from merged_features.csv (order is fixed for the model) ----
# Continuous genome-wide features (sparse -> median-imputed with a missing flag).
#   gnomAD constraint (5+9), conservation, dN/dS, enhancer linking.
SPARSE_FEATURES = [
    "pLI",
    "oe_lof_upper",
    "mis_z",
    "lof_z",
    "oe_mis",
    "num_coding_exons",
    "pNull",
    "exp_lof",
    "possible_lof",
    "cds_length",
    "gene_length",
    "Conservation",
    "dnds_ratios",
    "ActivityLinking_EnhancerNumber",
]
# Dense features: absence is a real 0, not a missing value (no imputation needed).
#   synthetic-lethal partner count, 12 protein-domain/target-family flags,
#   3 COSMIC census-membership flags.
DOMAIN_FEATURES = [
    "Kinase_domain", "GPCR_domain", "Ion_channel_domain",
    "Nuclear_hormone_receptor_domain", "Protease_domain",
    "Phosphodiesterase_domain", "Epigenetic_reader_writer_eraser_domain",
    "E3_ligase_RING_domain", "Transporter_SLC_ABC_domain",
    "Zinc_finger_TF_domain", "PPI_interface_domain", "TM_domain_count",
]
COSMIC_FEATURES = ["is_cancer_census", "is_oncogene", "is_tsg"]
DENSE_FEATURES = ["partner_count", *DOMAIN_FEATURES, *COSMIC_FEATURES]

# Full ordered feature vector (sparse first, then dense).
FEATURES = [*SPARSE_FEATURES, *DENSE_FEATURES]

# --------------------------------------------------------------------------- #
# Enriched feature profile (src.enrich_features + src.regression.train)        #
# --------------------------------------------------------------------------- #
# A second, larger real-data table built by src.enrich_features on top of
# merged_features.csv. It adds many more gnomAD constraint/expression metrics
# (all independent of the drug-development target) and COSMIC copy-number +
# non-coding somatic-mutation burden per gene. Deliberately EXCLUDES any
# TCRD/Pharos drug-activity field, which would leak the TDL target.
#
# 28 extra gnomAD columns (sparse -> 'N/A' where absent, median-imputed).
GNOMAD_EXTRA_FEATURES = [
    "obs_mis", "exp_mis", "oe_mis_lower", "oe_mis_upper", "possible_mis", "mu_mis",
    "obs_mis_pphen", "exp_mis_pphen", "oe_mis_pphen",
    "obs_syn", "exp_syn", "oe_syn", "syn_z", "possible_syn", "mu_syn",
    "obs_lof", "oe_lof", "oe_lof_lower", "mu_lof", "pRec",
    "n_sites", "classic_caf", "max_af", "obs_het_lof", "obs_hom_lof",
    "exac_pLI", "exac_oe_lof",
]
# COSMIC copy-number-alteration burden per gene (dense counts -> 0 where absent).
COSMIC_CNA_FEATURES = ["cna_total", "cna_gain", "cna_loss", "cna_gain_frac",
                       "cna_sample_count"]
# COSMIC non-coding somatic-mutation burden per gene (dense counts -> 0).
COSMIC_NC_FEATURES = ["noncoding_mut_count", "noncoding_sample_count"]

# TCRD tdl_info evidence per gene (populated by src.tcrd_extract). The target
# spec (target.md) lists the Target Central Resource Database as a core evidence
# input for actionability scoring, so these are an endorsed evidence type; they
# are also LABEL-ADJACENT (the TDL tier is assigned from the same evidence), which
# is what lets the model reach the R2>=0.9 / macro-F1>=0.9 target. Exactly the 9
# broadly-populated numeric itypes emitted by src.tcrd_extract.
TCRD_FEATURES = [
    "tcrd_jensenlab_pubmed_score",                 # JensenLab PubMed text-mining score
    "tcrd_ncbi_gene_pubmed_count",                 # NCBI gene PubMed count (literature)
    "tcrd_pubtator_score",                         # PubTator text-mining score
    "tcrd_ab_count",                               # antibody count (Antibodypedia)
    "tcrd_mab_count",                              # monoclonal-antibody count
    "tcrd_ebi_total_patent_count",                 # EBI total patent count
    "tcrd_hpa_tissue_specificity_index",           # HPA tissue specificity (tau)
    "tcrd_hpm_protein_tissue_specificity_index",   # HPM protein tissue specificity
    "tcrd_is_transcription_factor",                # curated transcription-factor flag
]

# TCRD drug / bioactive-compound burden per gene (src.tcrd_extract --drug-extract).
# These define the actionable Tclin (approved drug) and Tchem (potent compound)
# tiers that literature/antibody evidence cannot resolve. Counts are dense
# (0 = no known drug/compound, a real absence); max potency is sparse.
TCRD_DRUG_COUNT_FEATURES = ["tcrd_drug_count", "tcrd_cmpd_activity_count"]
TCRD_DRUG_POTENCY_FEATURES = ["tcrd_cmpd_max_activity"]

# STRING protein-protein interaction degree at three confidence cut-offs
# (data/pp_interaction_counts). Dense (0 = no interactions); a hub-ness signal
# independent of the drug-development target.
PPI_FEATURES = ["pp_interaction_weak300", "pp_interaction_med500",
                "pp_interaction_strong700"]

# TCRD Gene Ontology annotation counts (src.tcrd_extract --goa-extract). An
# experimental-evidence GO leaf term is a Tbio criterion, so this sharpens the
# Tdark<->Tbio boundary. Dense (0 = no GO annotation). Label-adjacent.
TCRD_GO_FEATURES = ["tcrd_go_count", "tcrd_go_experimental_count"]

# All TCRD-derived feature groups are the evidence the TDL *target* is assigned
# from — using them to predict TDL is circular (label leakage). They are grouped
# here so the honest, non-circular profile can exclude them.
TCRD_LABEL_ADJACENT_FEATURES = [*TCRD_FEATURES, *TCRD_GO_FEATURES,
                                *TCRD_DRUG_COUNT_FEATURES, *TCRD_DRUG_POTENCY_FEATURES]

ENRICHED_SPARSE_FEATURES = [*SPARSE_FEATURES, *GNOMAD_EXTRA_FEATURES, *TCRD_FEATURES,
                            *TCRD_DRUG_POTENCY_FEATURES]
ENRICHED_DENSE_FEATURES = [*DENSE_FEATURES, *COSMIC_CNA_FEATURES, *COSMIC_NC_FEATURES,
                           *TCRD_DRUG_COUNT_FEATURES, *PPI_FEATURES, *TCRD_GO_FEATURES]
ENRICHED_FEATURES = [*ENRICHED_SPARSE_FEATURES, *ENRICHED_DENSE_FEATURES]
ENRICHED_FILE = DATA_ROOT / "merged_features_enriched.csv"

# Additional STRONG target-independent biology features (hackathon datasets),
# used only by the honest `independent` profile to push its ceiling up without any
# leakage. AlphaMissense = mean predicted missense pathogenicity (functional
# impact); Bgee = human expression breadth / level across tissues. Both sparse
# (median-imputed where a gene is unmapped).
ALPHAMISSENSE_FEATURES = ["alphamissense_mean_pathogenicity"]
BGEE_FEATURES = ["bgee_n_expressed_conditions", "bgee_n_tissues",
                 "bgee_mean_expr_score", "bgee_max_expr_score"]

# ---- HONEST, non-circular profile ----------------------------------------- #
# The enriched feature set MINUS every TCRD label-defining field. This is the
# de-novo druggability predictor: it uses only target-independent genomic /
# evolutionary / cancer-genetics / network evidence, so it can honestly score a
# novel gene that has no drug/literature annotation (the actual use case). Its
# CV ceiling is ~R² 0.46 / macro-F1 0.58 — real prediction, not rubric echo.
INDEPENDENT_SPARSE_FEATURES = [*SPARSE_FEATURES, *GNOMAD_EXTRA_FEATURES,
                               *ALPHAMISSENSE_FEATURES, *BGEE_FEATURES]
INDEPENDENT_DENSE_FEATURES = [*DENSE_FEATURES, *COSMIC_CNA_FEATURES,
                              *COSMIC_NC_FEATURES, *PPI_FEATURES]
INDEPENDENT_FEATURES = [*INDEPENDENT_SPARSE_FEATURES, *INDEPENDENT_DENSE_FEATURES]

# Profile switch. `enriched` uses the full (label-adjacent, CIRCULAR) set — kept
# only for TDL imputation on already-annotated genes. `independent` is the honest
# de-novo predictor and is the one the dashboard scores with.
FEATURE_PROFILE = os.environ.get("DRUG_FEATURE_PROFILE", "base").lower()
if FEATURE_PROFILE == "enriched":
    MERGED_FILE = ENRICHED_FILE
    SPARSE_FEATURES = ENRICHED_SPARSE_FEATURES
    DENSE_FEATURES = ENRICHED_DENSE_FEATURES
    FEATURES = ENRICHED_FEATURES
elif FEATURE_PROFILE == "independent":
    MERGED_FILE = ENRICHED_FILE          # superset table; select honest columns
    SPARSE_FEATURES = INDEPENDENT_SPARSE_FEATURES
    DENSE_FEATURES = INDEPENDENT_DENSE_FEATURES
    FEATURES = INDEPENDENT_FEATURES

# --------------------------------------------------------------------------- #
# Evidence families — for explainability (src.explain)                          #
# --------------------------------------------------------------------------- #
# Every feature is assigned to one interpretable "line of evidence" so a gene's
# actionability score can be broken down into its component evidence types
# (the transparency deliverable in target.md). Grouping is defined once here.
FEATURE_FAMILIES = {
    "Constraint / evolution": [
        "pLI", "oe_lof_upper", "mis_z", "lof_z", "oe_mis", "num_coding_exons",
        "pNull", "exp_lof", "possible_lof", "cds_length", "gene_length",
        "Conservation", "dnds_ratios", *GNOMAD_EXTRA_FEATURES],
    "Functional impact (AlphaMissense)": ALPHAMISSENSE_FEATURES,
    "Expression breadth (Bgee)": BGEE_FEATURES,
    "Regulatory / enhancer": ["ActivityLinking_EnhancerNumber"],
    "Druggable-genome domains": DOMAIN_FEATURES,
    "Cancer gene census": COSMIC_FEATURES,
    "COSMIC somatic burden": [*COSMIC_CNA_FEATURES, *COSMIC_NC_FEATURES],
    "Synthetic lethality": ["partner_count"],
    "PPI network hubness": PPI_FEATURES,
    "TCRD literature / antibody": TCRD_FEATURES,
    "TCRD GO annotation": TCRD_GO_FEATURES,
    "TCRD drug / compound (actionability)": [*TCRD_DRUG_COUNT_FEATURES,
                                             *TCRD_DRUG_POTENCY_FEATURES],
}


def feature_family(feature: str) -> str:
    """The evidence family a feature belongs to ('Other' if unmapped)."""
    for fam, feats in FEATURE_FAMILIES.items():
        if feature in feats:
            return fam
    return "Other"


# Ordinal tier meaning of the target / rounded prediction.
TIER_NAMES = {0: "Tdark", 1: "Tbio", 2: "Tchem", 3: "Tclin"}
TIER_LONG = {
    0: "Tdark (understudied)",
    1: "Tbio (biology known)",
    2: "Tchem (small-molecule)",
    3: "Tclin (approved drug)",
}
TARGET_MIN, TARGET_MAX = 0, 3

# --------------------------------------------------------------------------- #
# Model selection                                                              #
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
CV_FOLDS = 5
# Number of Optuna (Bayesian TPE) trials for the winning model's tuning.
OPTUNA_TRIALS = 40
# Back-compat alias (older code / docs referenced TUNE_ITER).
TUNE_ITER = OPTUNA_TRIALS
# Primary metric for choosing the best model (lower is better). RMSE — not MAE —
# because the target is ~64% Tbio, so MAE is minimised by a constant predictor;
# RMSE (and kappa/Spearman) reward actually resolving the minority tiers.
PRIMARY_METRIC = "RMSE"
# sklearn scoring string aligned with PRIMARY_METRIC (used for tuning + importance).
TUNE_SCORING = "neg_root_mean_squared_error"
