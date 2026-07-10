"""Explainability for the druggability models — regression and classification.

Turns the model from a black box into a transparent, per-gene actionability
rationale (the transparency deliverable in target.md: "each gene's score broken
into its component evidence types"). Everything is driven by SHAP values on the
fitted model, then collapsed from transformed columns back to input features and
grouped into the interpretable evidence families defined in
``config.FEATURE_FAMILIES``.

Outputs (under ``outputs/<output_dir>/explain/``):
  feature_shap_importance.csv    mean|SHAP| per input feature (+ its family)
  evidence_family_importance.csv summed |SHAP| per evidence family (% of total)
  per_gene_evidence.csv          every gene's prediction decomposed by family
  figures/shap_feature_importance.png
  figures/evidence_family_importance.png
  figures/gene_evidence_<GENE>.png     per-gene waterfall for example genes

Run (after the model is trained):
  python -m src.explain --version 12                 # regression run 12
  DRUG_FEATURE_PROFILE=enriched python -m src.explain --version 12
  python -m src.explain --classification             # the enriched classifier
"""

from __future__ import annotations

import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config
from .data import load_dataset
from .utils import log, start_log, close_log

warnings.filterwarnings("ignore")

ACCENT, POS, NEG, GREY = "#0072B2", "#C44E52", "#4C72B0", "#8C8C8C"
_FAM_ORDER = list(config.FEATURE_FAMILIES)


# --------------------------------------------------------------------------- #
# SHAP helpers                                                                 #
# --------------------------------------------------------------------------- #
def _shap_on_inputs(pipeline, X):
    """Return (shap_df, base_value): SHAP per INPUT feature (transformed columns,
    incl. their missing-indicators, collapsed back to the input feature). For a
    multiclass classifier the per-class SHAP magnitudes are summed."""
    import shap
    model = pipeline.named_steps["model"]
    Xt = pipeline[:-1].transform(X)
    tnames = list(pipeline[:-1].get_feature_names_out())
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(Xt)
    base = expl.expected_value
    # Normalise SHAP output across shap versions / task types to a 2D
    # (n_samples, n_transformed_features) magnitude matrix:
    #   regression -> 2D already; multiclass -> list of 2D (old shap) or a 3D
    #   (n, features, classes) array (new shap). Sum |contribution| over classes.
    if isinstance(sv, list):
        sv = np.sum([np.abs(s) for s in sv], axis=0)
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = np.abs(sv).sum(axis=2)
    base = float(np.mean(np.ravel(np.asarray(base, dtype=float))))
    # collapse transformed columns to input features
    cols = {}
    for f in config.FEATURES:
        idx = [i for i, t in enumerate(tnames)
               if t == f or t == f"missingindicator_{f}"]
        cols[f] = sv[:, idx].sum(axis=1) if idx else np.zeros(len(X))
    return pd.DataFrame(cols, index=X.index), base


def _family_matrix(shap_df):
    """Collapse per-feature SHAP into per-family SHAP (signed, summed)."""
    fam = {}
    for family, feats in config.FEATURE_FAMILIES.items():
        present = [f for f in feats if f in shap_df.columns]
        fam[family] = shap_df[present].sum(axis=1) if present else 0.0
    return pd.DataFrame(fam, index=shap_df.index)


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
def _bar(series, title, xlabel, path, color=ACCENT, fmt="{:.3f}"):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.32 * len(s) + 1)))
    ax.barh(np.arange(len(s)), s.values, color=color, height=0.7)
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.01, i, fmt.format(v), va="center", fontsize=8.5)
    ax.set_yticks(np.arange(len(s)), s.index, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {path.name}")


def _gene_waterfall(fam_row, base, pred, gene, path):
    contrib = fam_row[fam_row.abs() > 1e-6].sort_values()
    colors = [NEG if v < 0 else POS for v in contrib.values]
    fig, ax = plt.subplots(figsize=(8.5, max(3, 0.4 * len(contrib) + 1.5)))
    ax.barh(np.arange(len(contrib)), contrib.values, color=colors, height=0.7)
    for i, v in enumerate(contrib.values):
        ax.text(v + (0.01 if v >= 0 else -0.01) * abs(contrib).max(), i,
                f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.axvline(0, color="#222", lw=1)
    ax.set_yticks(np.arange(len(contrib)), contrib.index, fontsize=9)
    ax.set_xlabel("evidence-family contribution to the predicted tier (SHAP)")
    ax.set_title(f"{gene}  ·  baseline {base:.2f} + evidence = predicted {pred:.2f}",
                 loc="left", fontweight="bold", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  wrote {path.name}")


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def explain(version=None, classification=False, example_genes=None):
    ds = load_dataset()
    if classification:
        from .classification import classify
        model_file, out_dir = classify.MODEL_FILE, classify.OUTPUT_DIR
        task = "classification"
    else:
        version = config.resolve_version(version)
        run = config.run_dirs(version)
        model_file, out_dir = run["model_file"], run["output_dir"]
        task = f"regression (run {version})"
    if not model_file.exists():
        raise FileNotFoundError(f"{model_file} not found — train the model first")
    exp_dir = out_dir / "explain"
    fig_dir = exp_dir / "figures"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log(f"Explaining {task} model: {model_file}")

    pipeline = joblib.load(model_file)
    X, genes = ds.X, ds.genes.reset_index(drop=True)
    X = X.reset_index(drop=True)
    log(f"Computing SHAP on {len(X):,} labelled genes ({len(config.FEATURES)} features)...")
    shap_df, base = _shap_on_inputs(pipeline, X)
    fam_df = _family_matrix(shap_df)

    # 1. global per-feature importance (mean |SHAP|)
    feat_imp = shap_df.abs().mean().sort_values(ascending=False)
    feat_tbl = pd.DataFrame({
        "feature": feat_imp.index,
        "mean_abs_shap": feat_imp.values,
        "evidence_family": [config.feature_family(f) for f in feat_imp.index],
    })
    feat_tbl["pct_of_total"] = (feat_tbl["mean_abs_shap"]
                                / feat_tbl["mean_abs_shap"].sum() * 100).round(2)
    feat_tbl.to_csv(exp_dir / "feature_shap_importance.csv", index=False)

    # 2. evidence-family importance (the headline transparency table)
    fam_imp = fam_df.abs().mean().sort_values(ascending=False)
    fam_tbl = pd.DataFrame({"evidence_family": fam_imp.index,
                            "mean_abs_shap": fam_imp.values})
    fam_tbl["pct_of_total"] = (fam_tbl["mean_abs_shap"]
                               / fam_tbl["mean_abs_shap"].sum() * 100).round(2)
    fam_tbl.to_csv(exp_dir / "evidence_family_importance.csv", index=False)
    log("Evidence-family contribution (% of total |SHAP|):")
    for _, r in fam_tbl.iterrows():
        log(f"    {r['evidence_family']:<40} {r['pct_of_total']:5.1f}%")

    # 3. per-gene evidence decomposition (every gene, by family)
    pred = pipeline.predict(X)
    per_gene = fam_df.copy()
    per_gene.insert(0, "gene", genes.values)
    per_gene.insert(1, "baseline", round(base, 4))
    per_gene.insert(2, "prediction", np.round(pred, 4) if not classification else pred)
    per_gene.to_csv(exp_dir / "per_gene_evidence.csv", index=False)

    # figures
    top_feats = feat_imp.head(20)
    _bar(top_feats, f"Top-20 feature importance (SHAP) — {task}",
         "mean |SHAP|", fig_dir / "shap_feature_importance.png")
    _bar(fam_imp, f"Evidence-family importance (SHAP) — {task}",
         "mean |SHAP| across genes", fig_dir / "evidence_family_importance.png", color="#2E6FB0")

    # per-gene waterfalls for a few illustrative genes
    if example_genes is None:
        order = np.argsort(pred)[::-1]
        example_genes = list(pd.Series(genes.values).iloc[order].head(4)) + \
                        list(pd.Series(genes.values).iloc[order].tail(2))
    for g in example_genes:
        m = genes.values == g
        if m.any():
            i = int(np.where(m)[0][0])
            _gene_waterfall(fam_df.iloc[i], base, float(pred[i]), g,
                            fig_dir / f"gene_evidence_{g}.png")

    log(f"Explainability written to {exp_dir}")
    print(f"Explainability: {exp_dir}")
    return fam_tbl


def main():
    p = argparse.ArgumentParser(description="Explain a druggability model with SHAP")
    p.add_argument("--version", type=int, default=None, help="regression run version")
    p.add_argument("--classification", action="store_true", help="explain the classifier")
    p.add_argument("--genes", default=None, help="comma-separated example genes for waterfalls")
    a = p.parse_args()
    log_dir = (config.OUTPUT_ROOT / "logs")
    start_log("explain", log_dir=log_dir)
    try:
        explain(a.version, a.classification,
                a.genes.split(",") if a.genes else None)
    finally:
        close_log()


if __name__ == "__main__":
    main()
