from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

from .config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, LABEL_COLUMN


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_json(path: str | Path, payload: dict) -> None:
    ensure_parent(path)
    Path(path).write_text(json.dumps(payload, indent=2))


def validate_columns(df: pd.DataFrame, require_label: bool = False) -> None:
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    if require_label:
        required.add(LABEL_COLUMN)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def fixed_0_1(s: pd.Series, max_value: float = 1.0) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0)
    return (s / max_value).clip(0, 1)
