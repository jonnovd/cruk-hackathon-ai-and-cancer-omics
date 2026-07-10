"""Load and prepare the merged feature table for modelling.

Reads ``data/merged_features.csv`` (built by ``src.merge_features``), turns the
literal ``'N/A'`` markers back into real NaNs, coerces feature/target dtypes and
splits the rows into the **labelled** set (``TDL_target`` present — used for
training/evaluation) and the **unlabelled** set (used only for prediction).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .utils import log


@dataclass
class Dataset:
    frame: pd.DataFrame           # full table (all genes), features as float w/ NaN
    labelled: pd.DataFrame        # rows with a target
    unlabelled: pd.DataFrame      # rows without a target
    X: pd.DataFrame               # labelled features
    y: np.ndarray                 # labelled target (int 0-3, used as float in reg)
    genes: pd.Series              # labelled gene symbols


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 'N/A' -> NaN across the whole frame, then numeric coercion of model columns.
    df = df.replace({"N/A": np.nan})
    for col in config.FEATURES + [config.TARGET]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_dataset(path=None) -> Dataset:
    path = path or config.MERGED_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — build it first with `python -m src.merge_features`.")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in [config.ID_COLUMN, *config.FEATURES, config.TARGET]
               if c not in raw.columns]
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")

    df = _coerce(raw)
    labelled = df[df[config.TARGET].notna()].reset_index(drop=True)
    unlabelled = df[df[config.TARGET].isna()].reset_index(drop=True)

    X = labelled[config.FEATURES].copy()
    y = labelled[config.TARGET].to_numpy().astype(int)

    log(f"Loaded {path.name}: {len(df):,} genes "
        f"({len(labelled):,} labelled, {len(unlabelled):,} unlabelled)")
    log("Label distribution: "
        + ", ".join(f"{config.TIER_NAMES[k]}({k})={int((y == k).sum())}"
                    for k in range(4)))
    log("Feature completeness (labelled): "
        + ", ".join(f"{c}={X[c].notna().mean()*100:.1f}%" for c in config.FEATURES))
    return Dataset(frame=df, labelled=labelled, unlabelled=unlabelled,
                   X=X, y=y, genes=labelled[config.ID_COLUMN])
