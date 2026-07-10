"""Shared helpers: logging (stderr + file), symbol normalisation, small IO."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# --------------------------------------------------------------------------- #
# Logging — every message goes to stderr and, once configured, to a log file.  #
# --------------------------------------------------------------------------- #
_LOG_FH = None  # type: ignore


def start_log(name: str = "pipeline", log_dir: Path | None = None) -> Path:
    """Open a timestamped log file (under ``log_dir``, default outputs/) and return it."""
    global _LOG_FH
    log_dir = log_dir or (config.OUTPUT_ROOT / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = log_dir / f"{name}_{stamp}.log"
    _LOG_FH = open(path, "a", encoding="utf-8")
    log(f"=== log started: {path} ===")
    return path


def log(message: str) -> None:
    """Timestamped progress line to stderr and (if open) the log file."""
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, file=sys.stderr, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def close_log() -> None:
    global _LOG_FH
    if _LOG_FH is not None:
        log("=== log closed ===")
        _LOG_FH.close()
        _LOG_FH = None


# --------------------------------------------------------------------------- #
# IO helpers                                                                   #
# --------------------------------------------------------------------------- #
def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_json(path: str | Path, payload: dict) -> None:
    ensure_parent(path)
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default))


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


# --------------------------------------------------------------------------- #
# Gene-symbol normalisation                                                    #
# --------------------------------------------------------------------------- #
def normalise_symbol(symbol) -> str:
    """Canonicalise a gene symbol for cross-source matching (upper, trimmed)."""
    if symbol is None or (isinstance(symbol, float) and np.isnan(symbol)):
        return ""
    s = str(symbol).strip().strip('"').upper()
    return "" if s in {"", "NA", "NAN", "NONE"} else s


def log_norm(count: float, cap: float) -> float:
    """log1p(count) / log1p(cap), clipped to [0, 1]."""
    import math
    return float(np.clip(math.log1p(max(count, 0.0)) / math.log1p(cap), 0.0, 1.0))
