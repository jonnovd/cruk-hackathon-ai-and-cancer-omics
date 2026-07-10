NUMERIC_FEATURES = [
    "conservation_score",
    "functional_impact_score",
    "domain_overlap_score",
    "oncokb_level_numeric",
    "cosmic_cgc_flag",
    "literature_support_score",
    "drug_target_score",
    "synthetic_lethal_score",
    "cross_species_recurrence",
    "human_cancer_relevance_score",
]

CATEGORICAL_FEATURES = ["gene_class", "species", "cancer_type"]

ID_COLUMNS = ["gene", "human_ortholog"]

LABEL_COLUMN = "label_actionable"
