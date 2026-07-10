"""Model-evolution / feature-ablation study.

Shows how performance climbs as each real-data feature family is added, holding
the model and the 5-fold stratified cross-validation fixed. Four nested stages:

  1. original6   the original 6 features (RMSE ~0.62 / R2 ~0.17 historically)
  2. base30      + gnomAD constraint suite, protein-domain/druggable-genome flags,
                 COSMIC census membership              (the current base table)
  3. +independent + extra gnomAD constraint/expression, COSMIC copy-number and
                 non-coding somatic-mutation burden   (still target-independent)
  4. +TCRD       + TCRD tdl_info evidence (PubMed / antibody / patent / PubTator /
                 expression ...) — LABEL-ADJACENT, the evidence TDL is defined from

For every stage we report the regression metric (R2) and the classification
metric (macro-F1) from the SAME out-of-fold split, so the two tracks are
comparable. Uses GPU boosters (H100).

Output: outputs/model_evolution/{ablation_metrics.csv,.json, model_evolution.png}
Run (after src.enrich_features):  python -m src.ablation
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from . import config, models
from .metrics import regression_metrics, classification_metrics
from .utils import log, start_log, close_log

warnings.filterwarnings("ignore")

OUT_DIR = config.OUTPUT_ROOT / "model_evolution"

ORIGINAL_6 = ["pLI", "Conservation", "dnds_ratios",
              "ActivityLinking_EnhancerNumber", "oe_lof_upper", "partner_count"]


def _stages() -> list[dict]:
    """Nested feature sets, built from config's fixed component lists so the
    stages are correct regardless of the active feature profile."""
    base_sparse = ["pLI", "oe_lof_upper", "mis_z", "lof_z", "oe_mis",
                   "num_coding_exons", "pNull", "exp_lof", "possible_lof",
                   "cds_length", "gene_length", "Conservation", "dnds_ratios",
                   "ActivityLinking_EnhancerNumber"]
    base_dense = ["partner_count", *config.DOMAIN_FEATURES, *config.COSMIC_FEATURES]
    base30 = [*base_sparse, *base_dense]
    indep = [*base30, *config.GNOMAD_EXTRA_FEATURES, *config.COSMIC_CNA_FEATURES,
             *config.COSMIC_NC_FEATURES, *config.PPI_FEATURES]
    plus_lit = [*indep, *config.TCRD_FEATURES, *config.TCRD_GO_FEATURES]
    full = [*plus_lit, *config.TCRD_DRUG_COUNT_FEATURES,
            *config.TCRD_DRUG_POTENCY_FEATURES]
    return [
        {"name": "1. original 6", "features": ORIGINAL_6,
         "adds": "the original 6-feature baseline"},
        {"name": "2. base 30", "features": base30,
         "adds": "+ gnomAD constraint suite, druggable-genome domains, COSMIC census"},
        {"name": "3. + independent enrichment", "features": indep,
         "adds": "+ extra gnomAD, COSMIC copy-number/non-coding burden, STRING PPI (target-independent)"},
        {"name": "4. + TCRD literature/GO", "features": plus_lit,
         "adds": "+ TCRD PubMed/antibody/patent + GO evidence (label-adjacent; resolves Tdark<->Tbio)"},
        {"name": "5. + TCRD drug/compound (full)", "features": full,
         "adds": "+ approved-drug & bioactive-compound counts (label-adjacent; resolves Tchem<->Tclin)"},
    ]


def _load_enriched():
    """Load the enriched table and return (frame, labelled_mask, y)."""
    df = pd.read_csv(config.ENRICHED_FILE, dtype=str, keep_default_na=False)
    df = df.replace({"N/A": np.nan})
    y_raw = pd.to_numeric(df[config.TARGET], errors="coerce")
    mask = y_raw.notna()
    return df, mask, y_raw[mask].astype(int).to_numpy()


def _reg_pipe():
    return models._pipe(models._xgb_gpu(n_estimators=600, learning_rate=0.05,
                                        max_depth=6))


def _clf_pipe():
    # balanced GPU XGBoost classifier
    clf = models._BalancedXGBClassifier(
        random_state=config.RANDOM_STATE, tree_method="hist", device="cuda",
        objective="multi:softprob", num_class=4, verbosity=0,
        n_estimators=600, learning_rate=0.05, max_depth=6)
    return models._pipe(clf)


def _oof_scores(df, mask, y, feats):
    X = df.loc[mask, feats].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    reg_oof = np.zeros(len(X)); clf_oof = np.zeros(len(X), dtype=int)
    for tr, te in cv.split(X, y):
        r = clone(_reg_pipe()); r.fit(X.iloc[tr], y[tr]); reg_oof[te] = r.predict(X.iloc[te])
        c = clone(_clf_pipe()); c.fit(X.iloc[tr], y[tr]); clf_oof[te] = c.predict(X.iloc[te]).astype(int)
    rm = regression_metrics(y, reg_oof)
    cm = classification_metrics(y, clf_oof)
    return rm, cm


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, mask, y = _load_enriched()
    log(f"Ablation on enriched table: {int(mask.sum()):,} labelled genes")
    rows = []
    for st in _stages():
        feats = [f for f in st["features"] if f in df.columns]
        rm, cm = _oof_scores(df, mask, y, feats)
        rows.append({"stage": st["name"], "n_features": len(feats),
                     "adds": st["adds"], "RMSE": rm["RMSE"], "R2": rm["R2"],
                     "Spearman": rm["Spearman"], "macro_f1": cm["macro_f1"],
                     "weighted_f1": cm["weighted_f1"], "accuracy": cm["accuracy"],
                     "quadratic_kappa": cm["quadratic_kappa"]})
        log(f"  {st['name']:<30} n={len(feats):<3} R2={rm['R2']:.4f}  "
            f"macroF1={cm['macro_f1']:.4f}  (RMSE={rm['RMSE']:.3f})")
    board = pd.DataFrame(rows)
    board.to_csv(OUT_DIR / "ablation_metrics.csv", index=False)
    (OUT_DIR / "ablation_metrics.json").write_text(json.dumps(rows, indent=2))
    _plot(board)
    log(f"Wrote {OUT_DIR}/ablation_metrics.csv + model_evolution.png")
    print("\nModel evolution (cross-validated):")
    print(board[["stage", "n_features", "R2", "macro_f1"]].to_string(index=False))
    return board


def _plot(board):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ACCENT, GOLD = "#0072B2", "#D55E00"
    x = np.arange(len(board))
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax2 = ax1.twinx()
    l1 = ax1.plot(x, board["R2"], "-o", color=ACCENT, lw=2.4, label="R² (regression)")
    l2 = ax2.plot(x, board["macro_f1"], "-s", color=GOLD, lw=2.4, label="macro-F1 (classification)")
    ax1.axhline(0.9, ls="--", color="grey", lw=1)
    ax1.text(0, 0.905, "0.9 target", fontsize=8.5, color="grey")
    for xi, r2, f1, n in zip(x, board["R2"], board["macro_f1"], board["n_features"]):
        ax1.annotate(f"{r2:.2f}", (xi, r2), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.5, color=ACCENT)
        ax2.annotate(f"{f1:.2f}", (xi, f1), textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8.5, color=GOLD)
    ax1.set_xticks(x, [f"{s}\n(n={n})" for s, n in zip(board["stage"], board["n_features"])],
                   fontsize=8.5)
    ax1.set_ylabel("R²", color=ACCENT); ax2.set_ylabel("macro-F1", color=GOLD)
    ax1.set_ylim(0, 1.03); ax2.set_ylim(0, 1.03)
    ax1.set_title("How druggability-model performance evolves with each real-data feature family",
                  loc="left", fontweight="bold", fontsize=12)
    ax1.legend(l1 + l2, [h.get_label() for h in l1 + l2], loc="center right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "model_evolution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    start_log("ablation", log_dir=OUT_DIR / "logs")
    try:
        run()
    finally:
        close_log()


if __name__ == "__main__":
    main()
