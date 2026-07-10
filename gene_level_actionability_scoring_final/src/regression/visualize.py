"""High-quality visualisations for the druggability regression model.

Reads the artifacts written by ``src.train`` / ``src.score`` and renders a suite
of publication-quality PNGs to ``outputs/figures/``. One consistent, colour-blind
-safe design system (Okabe-Ito). Everything shown is from the 5-fold
cross-validated out-of-fold predictions on the real merged data.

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

from .. import config
from ..data import load_dataset
from ..utils import log, start_log, close_log

# --------------------------------------------------------------------------- #
# Design system                                                                #
# --------------------------------------------------------------------------- #
TIER_COLORS = {0: "#56B4E9", 1: "#009E73", 2: "#E69F00", 3: "#D55E00"}
ACCENT = "#0072B2"
GOLD = "#E69F00"
GREY = "#8C8C8C"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#F7FBFF", "#08519C"])
TIERS = [config.TIER_NAMES[k] for k in range(4)]

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def _title(ax, title, subtitle=None):
    ax.set_title(title, loc="left", pad=26 if subtitle else 12)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.5,
                color=GREY, va="bottom", ha="left")


_FIG_DIR = None  # set by make_all() to the active run's figure directory


def _save(fig, name):
    _FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(_FIG_DIR / name)
    plt.close(fig)
    log(f"  wrote {name}")


# --------------------------------------------------------------------------- #
# 00 summary card — headline CV metrics                                        #
# --------------------------------------------------------------------------- #
def summary_card(report):
    m = report["oof_metrics"]
    cards = [
        ("MAE", m["MAE"], "mean abs. error (0-3)"),
        ("RMSE", m["RMSE"], "root mean sq. error"),
        ("R²", m["R2"], "variance explained"),
        ("Spearman ρ", m["Spearman"], "rank correlation"),
        ("Quadratic κ", m["quadratic_kappa"], "ordinal agreement"),
        ("within-1 tier", m["within_1_tier"], "acc. ±1 tier"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5))
    for ax, (name, val, note) in zip(axes.ravel(), cards):
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0.04, 0.12), 0.92, 0.76, transform=ax.transAxes,
                     facecolor="#F2F7FC", edgecolor="#D5E3F0", lw=1.2))
        ax.text(0.5, 0.64, f"{val:.3f}", ha="center", va="center", fontsize=25,
                fontweight="bold", color=ACCENT, transform=ax.transAxes)
        ax.text(0.5, 0.37, name, ha="center", va="center", fontsize=12,
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.23, note, ha="center", va="center", fontsize=8.5,
                color=GREY, transform=ax.transAxes)
    fig.suptitle(f"Druggability regressor — {report['best_model']}  ·  "
                 f"{report['cv_folds']}-fold CV OOF  ·  {report['n_labelled']:,} genes",
                 x=0.09, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "00_summary_card.png")


# --------------------------------------------------------------------------- #
# 01 model comparison                                                          #
# --------------------------------------------------------------------------- #
def model_comparison(board):
    b = board.sort_values("RMSE", ascending=False)
    y = np.arange(len(b))
    colors = [GOLD if mdl == board.iloc[0]["model"] else ACCENT for mdl in b["model"]]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(y, b["RMSE"], color=colors, height=0.66,
            xerr=b.get("MAE_fold_std"), error_kw=dict(ecolor=GREY, lw=1))
    for i, (rmse, r2) in enumerate(zip(b["RMSE"], b["R2"])):
        ax.text(rmse + 0.003, i, f"RMSE={rmse:.3f}  R²={r2:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y, b["model"])
    ax.set_xlabel("cross-validated RMSE (lower is better)")
    ax.set_xlim(0.58, b["RMSE"].max() + 0.04)
    _title(ax, "Model selection", "5-fold OOF RMSE · gold = chosen best · baseline = predict-the-mean")
    _save(fig, "01_model_comparison.png")


# --------------------------------------------------------------------------- #
# 02 predicted vs true tier (separation)                                       #
# --------------------------------------------------------------------------- #
def prediction_by_tier(oof):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    data = [oof.loc[oof.true_tier == k, "pred_druggability"].values for k in range(4)]
    parts = ax.violinplot(data, positions=range(4), showextrema=False, showmedians=True, widths=0.8)
    for pc, k in zip(parts["bodies"], range(4)):
        pc.set_facecolor(TIER_COLORS[k]); pc.set_alpha(0.6)
    parts["cmedians"].set_color("#222")
    means = [d.mean() for d in data]
    ax.plot(range(4), means, "o-", color="#222", lw=1.5, label="mean prediction")
    ax.plot(range(4), range(4), "--", color=GREY, lw=1, label="ideal (y=x)")
    ax.set_xticks(range(4), [f"{TIERS[k]}\n(n={len(data[k])})" for k in range(4)])
    ax.set_xlabel("true TDL tier"); ax.set_ylabel("predicted druggability (0-3)")
    ax.legend(loc="upper left")
    _title(ax, "Predicted druggability rises with true tier",
           "out-of-fold predictions · violins per true tier")
    _save(fig, "02_prediction_by_tier.png")


# --------------------------------------------------------------------------- #
# 03 residuals                                                                 #
# --------------------------------------------------------------------------- #
def residuals(oof):
    resid = oof["pred_druggability"] - oof["true_tier"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].hist(resid, bins=40, color=ACCENT, alpha=0.85)
    axes[0].axvline(0, color="#222", ls="--", lw=1)
    axes[0].set_xlabel("residual (pred - true)"); axes[0].set_ylabel("genes")
    axes[0].set_title("Residual distribution", loc="left", fontweight="bold")
    # MAE per true tier
    mae = [np.mean(np.abs(resid[oof.true_tier == k])) for k in range(4)]
    axes[1].bar(range(4), mae, color=[TIER_COLORS[k] for k in range(4)], width=0.66)
    for k, v in enumerate(mae):
        axes[1].text(k, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(range(4), TIERS); axes[1].set_ylabel("mean abs. error")
    axes[1].set_title("Error by true tier", loc="left", fontweight="bold")
    fig.suptitle("Out-of-fold residuals", x=0.07, ha="left", fontsize=11, color=GREY)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "03_residuals.png")


# --------------------------------------------------------------------------- #
# 04 ordinal confusion (rounded prediction)                                    #
# --------------------------------------------------------------------------- #
def confusion(oof):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(oof.true_tier, oof.pred_tier, labels=[0, 1, 2, 3])
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title, fmt in [(axes[0], cm, "Counts", "d"),
                                (axes[1], cmn, "Row-normalised", ".2f")]:
        im = ax.imshow(mat, cmap=SEQ, vmin=0, vmax=mat.max())
        ax.set_xticks(range(4), TIERS); ax.set_yticks(range(4), TIERS)
        ax.set_xlabel("predicted tier (rounded)"); ax.set_ylabel("true tier")
        thr = mat.max() * 0.6
        for i in range(4):
            for j in range(4):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        fontsize=10, color="white" if mat[i, j] > thr else "#222")
        ax.set_title(title, loc="left", fontweight="bold"); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Ordinal confusion — prediction rounded to nearest tier (OOF)",
                 x=0.07, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=4)
    _save(fig, "04_ordinal_confusion.png")


# --------------------------------------------------------------------------- #
# 05 feature importance                                                        #
# --------------------------------------------------------------------------- #
def importance(imp):
    b = imp.sort_values("perm_importance")
    y = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(y, b["perm_importance"], xerr=b["perm_std"], color=ACCENT, height=0.62,
            error_kw=dict(ecolor=GREY, lw=1))
    for i, v in enumerate(b["perm_importance"]):
        ax.text(v + b["perm_std"].max() * 0.3, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y, b["feature"])
    ax.set_xlabel("permutation importance (rise in RMSE when shuffled)")
    _title(ax, "Feature importance", "permutation on the fitted model · ±std over 20 repeats")
    _save(fig, "05_feature_importance.png")


# --------------------------------------------------------------------------- #
# 06 CV stability across folds                                                 #
# --------------------------------------------------------------------------- #
def cv_stability(cvdf):
    folds = cvdf[cvdf["fold"].astype(str).str.isdigit()]
    metrics = ["MAE", "RMSE", "R2", "Spearman"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, mt in enumerate(metrics):
        vals = folds[mt].astype(float).values
        ax.scatter([i] * len(vals), vals, color=ACCENT, s=45, zorder=3, alpha=0.85)
        ax.hlines(vals.mean(), i - 0.22, i + 0.22, color=GOLD, lw=2.5, zorder=4)
        ax.text(i + 0.28, vals.mean(), f"{vals.mean():.3f}", va="center",
                fontsize=9, color="#B36B00", fontweight="bold")
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_ylabel("score")
    _title(ax, f"Cross-validation stability ({len(folds)} folds)",
           "dots = per-fold value · bar = mean · MAE/RMSE lower=better, R²/ρ higher=better")
    _save(fig, "06_cv_stability.png")


# --------------------------------------------------------------------------- #
# 07 calibration                                                               #
# --------------------------------------------------------------------------- #
def calibration(oof):
    q = pd.qcut(oof["pred_druggability"], 10, duplicates="drop")
    g = oof.groupby(q, observed=True).agg(mean_pred=("pred_druggability", "mean"),
                                          mean_true=("true_tier", "mean"),
                                          n=("true_tier", "size"))
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 3], [0, 3], "--", color=GREY, lw=1, label="perfect")
    ax.plot(g["mean_pred"], g["mean_true"], "-o", color=ACCENT, lw=2, label="model (decile bins)")
    ax.set_xlabel("mean predicted druggability"); ax.set_ylabel("mean true tier")
    ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.legend(loc="upper left")
    _title(ax, "Calibration", "true tier vs predicted, in prediction deciles (OOF)")
    _save(fig, "07_calibration.png")


# --------------------------------------------------------------------------- #
# 08 genome-wide druggability distribution                                     #
# --------------------------------------------------------------------------- #
def prediction_distribution(preds):
    fig, ax = plt.subplots(figsize=(9, 5))
    if "in_training_set" in preds.columns:
        lab = preds[preds.in_training_set == True]["druggability_score"]
        unl = preds[preds.in_training_set != True]["druggability_score"]
        ax.hist([lab, unl], bins=40, stacked=True, color=[ACCENT, "#BBBBBB"],
                label=[f"labelled (n={len(lab):,})", f"unlabelled (n={len(unl):,})"])
        ax.legend(loc="upper right")
    else:
        ax.hist(preds["druggability_score"], bins=40, color=ACCENT)
    ax.set_xlabel("predicted druggability score (0-100)"); ax.set_ylabel("genes")
    _title(ax, "Genome-wide druggability predictions",
           f"all {len(preds):,} genes scored by the final model")
    _save(fig, "08_prediction_distribution.png")


# --------------------------------------------------------------------------- #
# 09 feature vs target trends                                                  #
# --------------------------------------------------------------------------- #
def feature_trends(ds):
    lab = ds.labelled
    # Show the most target-associated features (up to 9) rather than a fixed 6,
    # so the plot scales with the enriched feature set.
    corr = {f: abs(pd.to_numeric(lab[f], errors="coerce").corr(
                   pd.to_numeric(lab[config.TARGET], errors="coerce")))
            for f in config.FEATURES}
    feats = [f for f, _ in sorted(corr.items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else 0))][:9]
    n = len(feats)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, feat in zip(axes, feats):
        col = pd.to_numeric(lab[feat], errors="coerce")
        data = [col[lab[config.TARGET] == k].dropna().values for k in range(4)]
        parts = ax.violinplot(data, positions=range(4), showextrema=False,
                              showmedians=True, widths=0.85)
        for pc, k in zip(parts["bodies"], range(4)):
            pc.set_facecolor(TIER_COLORS[k]); pc.set_alpha(0.6)
        parts["cmedians"].set_color("#222")
        ax.set_xticks(range(4), TIERS, fontsize=9)
        ax.set_title(f"{feat}  (|r|={corr[feat]:.2f})", loc="left", fontsize=10)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Top feature distributions by true TDL tier (real data)", x=0.07,
                 ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "09_feature_trends.png")


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def make_all(version=None):
    global _FIG_DIR
    version = config.resolve_version(version)
    run = config.run_dirs(version)
    _FIG_DIR = run["figure_dir"]
    log(f"Rendering figures for run version {version} -> outputs/{run['output_dir'].name}/figures")
    report = json.loads(run["report"].read_text())
    oof = pd.read_csv(run["oof"])
    board = pd.read_csv(run["model_selection"])
    cvdf = pd.read_csv(run["cv_csv"])
    imp = pd.read_csv(run["importance"])
    ds = load_dataset()

    summary_card(report)
    model_comparison(board)
    prediction_by_tier(oof)
    residuals(oof)
    confusion(oof)
    importance(imp)
    cv_stability(cvdf)
    calibration(oof)
    feature_trends(ds)
    if run["predictions"].exists():
        prediction_distribution(pd.read_csv(run["predictions"]))
    log(f"All figures written to {_FIG_DIR}")


def main() -> None:
    p = argparse.ArgumentParser(description="Render regression-model figures")
    p.add_argument("--version", type=int, default=None, help="Run version (default: latest)")
    args = p.parse_args()
    run = config.run_dirs(config.resolve_version(args.version))
    start_log("visualize", log_dir=run["log_dir"])
    try:
        make_all(args.version)
    finally:
        close_log()


if __name__ == "__main__":
    main()
