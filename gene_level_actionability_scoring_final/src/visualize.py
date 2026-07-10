"""High-quality model-performance and data visualisations.

Reads the artifacts produced by ``src.train`` (merged dataset, OOF predictions,
report, feature weights, per-fold metrics) and writes a suite of publication-
quality PNGs to ``outputs/figures/``. Every figure uses one consistent,
colour-blind-safe design system (Okabe-Ito categorical palette).

Run: ``python -m src.visualize``  (after ``python -m src.train``).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.calibration import calibration_curve

from . import config
from .utils import log, start_log, close_log

# --------------------------------------------------------------------------- #
# Design system                                                                #
# --------------------------------------------------------------------------- #
# Okabe-Ito, ordered so the 4 TDL tiers read Tdark(grey/blue)->Tclin(vermillion).
TIER_COLORS = {0: "#56B4E9", 1: "#009E73", 2: "#E69F00", 3: "#D55E00"}
ACCENT = "#0072B2"
GREYS = "#8C8C8C"
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#F7FBFF", "#08519C"])
TIER_LABELS = [config.LABEL_TO_TDL[k] for k in range(config.N_CLASSES)]

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def _title(ax, title, subtitle=None):
    pad = 26 if subtitle else 12
    ax.set_title(title, loc="left", pad=pad)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.5,
                color=GREYS, va="bottom", ha="left")


def _save(fig, name):
    path = config.FIGURE_DIR / name
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    log(f"  wrote {path.name}")
    return path


# --------------------------------------------------------------------------- #
# 1. Label distribution                                                        #
# --------------------------------------------------------------------------- #
def plot_label_distribution(df):
    counts = df[config.LABEL_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([TIER_LABELS[k] for k in counts.index], counts.values,
                  color=[TIER_COLORS[k] for k in counts.index], width=0.68)
    total = counts.sum()
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + total * 0.008,
                f"{v:,}\n{v/total*100:.1f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_ylabel("genes")
    ax.set_ylim(0, counts.max() * 1.18)
    _title(ax, "TDL label distribution",
           f"{total:,} genes  ·  ground truth = TCRD Target Development Level")
    return _save(fig, "01_label_distribution.png")


# --------------------------------------------------------------------------- #
# 2. Feature coverage                                                          #
# --------------------------------------------------------------------------- #
def plot_feature_coverage(df):
    n = len(df)
    cov = {}
    cov["conservation present"] = df["conservation_score"].notna().mean()
    cov["in COSMIC CGC"] = (df["cosmic_cgc_flag"] > 0).mean()
    cov["has SL partners"] = (df["synthetic_lethal_score"] > 0).mean()
    cov["is oncogene"] = (df["is_oncogene"] > 0).mean()
    cov["is TSG"] = (df["is_tsg"] > 0).mean()
    cov["somatic"] = (df["somatic_flag"] > 0).mean()
    s = pd.Series(cov).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(s.index, s.values * 100, color=ACCENT, height=0.62)
    for y, v in enumerate(s.values):
        ax.text(v * 100 + 1, y, f"{v*100:.1f}%  ({int(v*n):,})", va="center", fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xlabel("% of genes with signal present")
    _title(ax, "Real-data feature coverage", f"across {n:,} genes in the training universe")
    return _save(fig, "02_feature_coverage.png")


# --------------------------------------------------------------------------- #
# 3. Confusion matrix (counts + row-normalised)                                #
# --------------------------------------------------------------------------- #
def plot_confusion(report):
    cm = np.array(report["oof_confusion_matrix"])
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title, fmt in [
        (axes[0], cm, "Confusion matrix (counts)", "d"),
        (axes[1], cmn, "Confusion matrix (row-normalised)", ".2f"),
    ]:
        im = ax.imshow(mat, cmap=SEQ_CMAP, vmin=0, vmax=mat.max())
        ax.set_xticks(range(config.N_CLASSES), TIER_LABELS)
        ax.set_yticks(range(config.N_CLASSES), TIER_LABELS)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        thr = mat.max() * 0.6
        for i in range(config.N_CLASSES):
            for j in range(config.N_CLASSES):
                v = mat[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=10,
                        color="white" if v > thr else "#222")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Out-of-fold confusion — diagonal = correct tier", x=0.07,
                 ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=4)
    return _save(fig, "03_confusion_matrix.png")


# --------------------------------------------------------------------------- #
# 4. Per-class precision / recall / F1                                         #
# --------------------------------------------------------------------------- #
def plot_per_class_metrics(report):
    pc = report["oof_per_class"]
    metrics = ["precision", "recall", "f1"]
    x = np.arange(config.N_CLASSES)
    w = 0.26
    mcolors = [ACCENT, "#009E73", "#E69F00"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, m in enumerate(metrics):
        vals = [pc[TIER_LABELS[k]][m] for k in range(config.N_CLASSES)]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m.capitalize(), color=mcolors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"{TIER_LABELS[k]}\n(n={pc[TIER_LABELS[k]]['support']})"
                      for k in range(config.N_CLASSES)])
    ax.set_ylim(0, 1.05); ax.set_ylabel("score"); ax.legend(ncol=3, loc="upper right")
    _title(ax, "Per-class performance (out-of-fold)",
           "precision / recall / F1 per TDL tier")
    return _save(fig, "04_per_class_metrics.png")


# --------------------------------------------------------------------------- #
# 5. ROC curves (one-vs-rest)                                                  #
# --------------------------------------------------------------------------- #
def plot_roc(oof):
    y = oof["tdl_label"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for k in range(config.N_CLASSES):
        fpr, tpr, _ = roc_curve((y == k).astype(int), oof[f"prob_{TIER_LABELS[k]}"])
        ax.plot(fpr, tpr, color=TIER_COLORS[k], lw=2,
                label=f"{TIER_LABELS[k]}  AUC={auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color=GREYS, lw=1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", title="one-vs-rest")
    _title(ax, "ROC curves — one-vs-rest", "out-of-fold probabilities per TDL tier")
    return _save(fig, "05_roc_curves_ovr.png")


# --------------------------------------------------------------------------- #
# 6. Precision-Recall curves (one-vs-rest)                                     #
# --------------------------------------------------------------------------- #
def plot_pr(oof):
    y = oof["tdl_label"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for k in range(config.N_CLASSES):
        yk = (y == k).astype(int)
        prec, rec, _ = precision_recall_curve(yk, oof[f"prob_{TIER_LABELS[k]}"])
        ap = auc(rec, prec)
        ax.plot(rec, prec, color=TIER_COLORS[k], lw=2,
                label=f"{TIER_LABELS[k]}  AP≈{ap:.3f}  (base={yk.mean():.3f})")
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", title="one-vs-rest")
    _title(ax, "Precision-Recall curves", "out-of-fold, with per-class base rate")
    return _save(fig, "06_pr_curves_ovr.png")


# --------------------------------------------------------------------------- #
# 7. Feature importance (gain + SHAP)                                          #
# --------------------------------------------------------------------------- #
def plot_feature_importance(weights):
    w = weights.sort_values("gain_weight")
    y = np.arange(len(w))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(y - 0.2, w["gain_weight"] * 100, 0.38, color=ACCENT, label="gain")
    ax.barh(y + 0.2, w["shap_weight"] * 100, 0.38, color="#E69F00", label="mean |SHAP|")
    ax.set_yticks(y, w["feature"])
    for i, (g, s) in enumerate(zip(w["gain_weight"], w["shap_weight"])):
        ax.text(g * 100 + 0.5, i - 0.2, f"{g*100:.1f}%", va="center", fontsize=8)
        ax.text(s * 100 + 0.5, i + 0.2, f"{s*100:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("relative importance (%)"); ax.legend(loc="lower right")
    _title(ax, "Learned feature importance",
           "LightGBM split gain vs. mean |SHAP| (normalised)")
    return _save(fig, "07_feature_importance.png")


# --------------------------------------------------------------------------- #
# 8. Feature distributions by TDL class                                        #
# --------------------------------------------------------------------------- #
def plot_feature_distributions(df):
    feats = ["conservation_score", "synthetic_lethal_score", "cgc_tier_score",
             "n_tumour_types_score", "cosmic_cgc_flag", "is_oncogene"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feat in zip(axes.ravel(), feats):
        data = [df.loc[df[config.LABEL_COLUMN] == k, feat].dropna().values
                for k in range(config.N_CLASSES)]
        parts = ax.violinplot(data, showextrema=False, showmedians=True, widths=0.85)
        for pc, k in zip(parts["bodies"], range(config.N_CLASSES)):
            pc.set_facecolor(TIER_COLORS[k]); pc.set_alpha(0.65)
        parts["cmedians"].set_color("#222")
        ax.set_xticks(range(1, config.N_CLASSES + 1), TIER_LABELS, fontsize=9)
        ax.set_title(feat, loc="left", fontsize=11)
        ax.set_ylabel("value")
    fig.suptitle("Feature value distributions by TDL tier", x=0.09, ha="left",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, "08_feature_distributions_by_class.png")


# --------------------------------------------------------------------------- #
# 9. Feature correlation heatmap                                              #
# --------------------------------------------------------------------------- #
def plot_correlation(df):
    corr = df[config.NUMERIC_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8.5)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr.iloc[i, j]) > 0.55 else "#333")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    _title(ax, "Feature correlation matrix", "Pearson r across the agreed features")
    return _save(fig, "09_feature_correlation.png")


# --------------------------------------------------------------------------- #
# 10. Cross-validation stability                                              #
# --------------------------------------------------------------------------- #
def plot_cv_stability(cv):
    metrics = ["accuracy", "balanced_accuracy", "macro_f1",
               "quadratic_kappa", "roc_auc_ovr_macro"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, m in enumerate(metrics):
        vals = cv[m].values
        ax.scatter([i] * len(vals), vals, color=ACCENT, s=45, zorder=3, alpha=0.8)
        ax.hlines(vals.mean(), i - 0.22, i + 0.22, color="#D55E00", lw=2.5, zorder=4)
        ax.text(i + 0.28, vals.mean(), f"{vals.mean():.3f}", va="center", fontsize=9,
                color="#D55E00", fontweight="bold")
    ax.set_xticks(range(len(metrics)),
                  [m.replace("_", "\n") for m in metrics], fontsize=9)
    ax.set_ylabel("score"); ax.set_ylim(0, 1.0)
    _title(ax, f"Cross-validation stability ({len(cv)} folds)",
           "dots = per-fold values · bar = mean")
    return _save(fig, "10_cv_stability.png")


# --------------------------------------------------------------------------- #
# 11. Calibration of P(druggable)                                            #
# --------------------------------------------------------------------------- #
def plot_calibration(oof):
    y = (oof["tdl_label"] >= 2).astype(int)
    p = oof["p_druggable"]
    frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", color=GREYS, lw=1, label="perfect")
    ax.plot(mean_pred, frac, "-o", color=ACCENT, lw=2, label="model")
    ax.set_xlabel("mean predicted P(druggable)")
    ax.set_ylabel("observed fraction druggable (Tchem/Tclin)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(loc="upper left")
    _title(ax, "Calibration — P(druggable = Tchem/Tclin)",
           "out-of-fold, 10 quantile bins")
    return _save(fig, "11_calibration.png")


# --------------------------------------------------------------------------- #
# 12. Actionability score separation by true tier                            #
# --------------------------------------------------------------------------- #
def plot_score_separation(oof):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for k in range(config.N_CLASSES):
        vals = oof.loc[oof["tdl_label"] == k, "actionability_score"]
        ax.hist(vals, bins=30, range=(0, 100), density=True, histtype="stepfilled",
                alpha=0.45, color=TIER_COLORS[k], label=f"{TIER_LABELS[k]} (n={len(vals)})")
        ax.axvline(vals.median(), color=TIER_COLORS[k], ls="--", lw=1.5)
    ax.set_xlabel("derived actionability score (0-100)")
    ax.set_ylabel("density"); ax.legend(title="true TDL tier")
    _title(ax, "Actionability score separates the tiers",
           "dashed line = median score per true tier (out-of-fold)")
    return _save(fig, "12_score_separation.png")


# --------------------------------------------------------------------------- #
# 13. Metric summary card                                                     #
# --------------------------------------------------------------------------- #
def plot_summary(report):
    m = report["oof_metrics"]
    cards = [
        ("Accuracy", m["accuracy"], "vs 0.25 chance"),
        ("Balanced acc.", m["balanced_accuracy"], "mean per-class recall"),
        ("Macro F1", m["macro_f1"], "unweighted over tiers"),
        ("Quadratic κ", m["quadratic_kappa"], "ordinal agreement"),
        ("ROC-AUC (OvR)", m["roc_auc_ovr_macro"], "macro, one-vs-rest"),
        ("Log loss", m["log_loss"], "lower is better"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5))
    for ax, (name, val, note) in zip(axes.ravel(), cards):
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0.04, 0.12), 0.92, 0.76, transform=ax.transAxes,
                     facecolor="#F2F7FC", edgecolor="#D5E3F0", lw=1.2))
        ax.text(0.5, 0.66, f"{val:.3f}", ha="center", va="center", fontsize=26,
                fontweight="bold", color=ACCENT, transform=ax.transAxes)
        ax.text(0.5, 0.38, name, ha="center", va="center", fontsize=12,
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.24, note, ha="center", va="center", fontsize=8.5,
                color=GREYS, transform=ax.transAxes)
    fig.suptitle(f"Out-of-fold performance — {report['n_genes']:,} genes, "
                 f"{report['cv_folds']}-fold CV", x=0.09, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "00_summary_card.png")


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def make_all(out_root=None):
    o = config.OUTPUT_ROOT
    df = pd.read_csv(o / "merged_training_data.csv")
    oof = pd.read_csv(o / "oof_predictions.csv")
    cv = pd.read_csv(o / "cv_fold_metrics.csv")
    report = json.loads((o / "model_report.json").read_text())
    weights = pd.read_csv(o / "learned_feature_weights.csv")

    log("Rendering figures...")
    plot_summary(report)
    plot_label_distribution(df)
    plot_feature_coverage(df)
    plot_confusion(report)
    plot_per_class_metrics(report)
    plot_roc(oof)
    plot_pr(oof)
    plot_feature_importance(weights)
    plot_feature_distributions(df)
    plot_correlation(df)
    plot_cv_stability(cv)
    plot_calibration(oof)
    plot_score_separation(oof)
    log(f"All figures written to {config.FIGURE_DIR}")


def main() -> None:
    argparse.ArgumentParser(description="Render model-performance figures").parse_args()
    start_log("visualize")
    try:
        make_all()
    finally:
        close_log()


if __name__ == "__main__":
    main()
