"""Exact output format. The submission CSV contract lives only here.

Columns: ``bond_id, point, lo_50, hi_50, lo_80, hi_80, lo_90, hi_90, lo_95, hi_95,
confidence_flag, method`` (interval columns follow ``conformal.levels``). Floats are written
with a fixed 6-decimal format and ``\\n`` line endings so identical inputs give identical bytes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AppConfig, level_label

FLAGS = ("high", "medium", "low")
METHODS = ("last_trade", "model", "baseline", "fallback")


def output_columns(cfg: AppConfig) -> list[str]:
    """Ordered submission columns."""
    cols = ["bond_id", "point"]
    for lv in cfg.conformal.levels:
        cols += [f"lo_{level_label(lv)}", f"hi_{level_label(lv)}"]
    return [*cols, "confidence_flag", "method"]


def validate_output(df: pd.DataFrame, cfg: AppConfig) -> None:
    """Assert the contract: finite positive prices, nesting, allowed enum values."""
    num = [c for c in output_columns(cfg) if c not in ("bond_id", "confidence_flag", "method")]
    v = df[num].to_numpy(np.float64)
    if not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("output contains non-finite or non-positive prices")
    if not df["confidence_flag"].isin(FLAGS).all() or not df["method"].isin(METHODS).all():
        raise ValueError("output contains an invalid confidence_flag or method")
    levels = sorted(cfg.conformal.levels)
    p = df["point"].to_numpy()
    lo_prev, hi_prev = p, p
    for lv in levels:
        lo = df[f"lo_{level_label(lv)}"].to_numpy()
        hi = df[f"hi_{level_label(lv)}"].to_numpy()
        if (lo > lo_prev + 1e-9).any() or (hi < hi_prev - 1e-9).any():
            raise ValueError(f"intervals not nested at level {lv}")
        lo_prev, hi_prev = lo, hi


def write_predictions(df: pd.DataFrame, path: str | Path, cfg: AppConfig) -> None:
    """Validate and write the submission CSV (rows in the given order)."""
    out = df[output_columns(cfg)] if len(df) else pd.DataFrame(columns=output_columns(cfg))
    if len(out):
        validate_output(out, cfg)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def _clean(o: object) -> object:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, float):
        return round(o, 6)
    return o


def write_json(obj: dict[str, object], path: str | Path) -> None:
    """Write JSON with sorted keys, NaN/inf -> null, floats rounded to 6 d.p."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_clean(obj), indent=2, sort_keys=True) + "\n", encoding="utf-8")
