"""Compare every versioned training run and pick the champion.

Reads the append-only registry ``outputs/runs_index.csv`` (one row per run,
written by ``src.train``), ranks the runs by the primary CV metric, prints a
leaderboard, and writes:

  outputs/model_leaderboard.csv   ranked comparison (all runs, all metrics)
  outputs/model_leaderboard.png   RMSE / Spearman bar chart across runs

The champion is the run with the lowest cross-validated RMSE. ``--evaluate``
additionally runs evaluate + visualize + score on the champion so its full
artifact set is refreshed.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .. import config
from ..utils import log, start_log, close_log

ACCENT, GOLD, GREY = "#2E6FB0", "#D9A441", "#8895A3"


def leaderboard() -> pd.DataFrame:
    if not config.RUNS_INDEX.exists():
        raise FileNotFoundError(
            f"{config.RUNS_INDEX} not found — train at least one run first.")
    reg = pd.read_csv(config.RUNS_INDEX)
    reg = reg.sort_values("RMSE").reset_index(drop=True)
    reg.insert(0, "rank", np.arange(1, len(reg) + 1))
    return reg


def _plot(reg: pd.DataFrame) -> None:
    r = reg.sort_values("RMSE", ascending=False)
    labels = [f"v{v} · {m}" for v, m in zip(r["version"], r["best_model"])]
    y = np.arange(len(r))
    champ_v = reg.iloc[0]["version"]
    colors = [GOLD if v == champ_v else ACCENT for v in r["version"]]

    fig, axes = plt.subplots(1, 2, figsize=(13, max(3.2, 0.5 * len(r) + 1.2)))
    axes[0].barh(y, r["RMSE"], color=colors, height=0.66)
    for i, val in enumerate(r["RMSE"]):
        axes[0].text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=8.5)
    axes[0].set_yticks(y, labels, fontsize=9)
    axes[0].set_xlabel("cross-validated RMSE (lower is better)")
    axes[0].set_xlim(min(r["RMSE"]) - 0.03, max(r["RMSE"]) + 0.03)
    axes[0].set_title("RMSE by run  ·  gold = champion", loc="left", fontsize=11, fontweight="bold")

    if "Spearman" in r:
        axes[1].barh(y, r["Spearman"], color=colors, height=0.66)
        for i, val in enumerate(r["Spearman"]):
            axes[1].text(val + 0.004, i, f"{val:.3f}", va="center", fontsize=8.5)
        axes[1].set_yticks(y, labels, fontsize=9)
        axes[1].set_xlabel("Spearman ρ (higher is better)")
        axes[1].set_xlim(0, max(r["Spearman"]) + 0.08)
        axes[1].set_title("Rank correlation by run", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = config.OUTPUT_ROOT / "model_leaderboard.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    log(f"Wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Compare all runs and pick the champion")
    p.add_argument("--evaluate", action="store_true",
                   help="Run evaluate + visualize + score on the champion run.")
    args = p.parse_args()
    start_log("compare_runs", log_dir=config.OUTPUT_ROOT / "logs")
    try:
        reg = leaderboard()
        cols = ["rank", "version", "best_model", "MAE", "RMSE", "R2", "Spearman",
                "quadratic_kappa"]
        show = reg[[c for c in cols if c in reg.columns]]
        log("Leaderboard (ranked by cross-validated RMSE):\n" + show.to_string(index=False))
        out_csv = config.OUTPUT_ROOT / "model_leaderboard.csv"
        reg.to_csv(out_csv, index=False)
        log(f"Wrote {out_csv}")
        _plot(reg)

        champ = reg.iloc[0]
        log(f"CHAMPION: run v{int(champ['version'])} — {champ['best_model']} "
            f"(RMSE={champ['RMSE']:.4f}, Spearman={champ['Spearman']:.4f})")
        print(f"\nChampion: v{int(champ['version'])} {champ['best_model']}  "
              f"RMSE={champ['RMSE']:.4f}  R2={champ['R2']:.3f}  Spearman={champ['Spearman']:.3f}")

        if args.evaluate:
            from . import evaluate as _eval, visualize as _viz, score as _score
            v = int(champ["version"])
            log(f"Refreshing champion artifacts for v{v}...")
            _eval.evaluate(v)
            _viz.make_all(v)
            _score.score(version=v)
    finally:
        close_log()


if __name__ == "__main__":
    main()
