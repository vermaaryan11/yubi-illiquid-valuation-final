"""Interval helpers shared by the pipeline: CQR scale, segment keys, quantile picks, nesting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig
from src.features.builders import _group_keys

FloatArr = NDArray[np.float64]


def evidence_scale(x: pd.DataFrame, cfg: AppConfig) -> FloatArr:
    """Locally-weighted CQR scale: grows with fewer comparables and more staleness."""
    c = cfg.conformal
    if not c.normalize:
        return np.ones(len(x))
    n = x["comp_count"].to_numpy(np.float64)
    st = np.clip(x["staleness_days"].to_numpy(np.float64), 0, None)
    return 1.0 + c.evidence_count_weight / np.sqrt(1.0 + n) + c.evidence_staleness_weight * st / 365.0


def segment_keys(x: pd.DataFrame, cfg: AppConfig) -> list[NDArray[np.str_]]:
    """Mondrian segment keys at each configured hierarchy level (finest first)."""
    return [_group_keys(x, cols) for cols in cfg.conformal.segment_levels]


def q_index(quantiles: list[float], q: float) -> int:
    """Position of the fitted quantile closest to ``q``."""
    return int(np.argmin(np.abs(np.asarray(quantiles) - q)))


def level_bounds(qp: FloatArr, quantiles: list[float], level: float) -> tuple[FloatArr, FloatArr]:
    """Raw (lower, upper) quantile columns of a central ``level`` interval."""
    a = (1.0 - level) / 2.0
    return qp[:, q_index(quantiles, a)], qp[:, q_index(quantiles, 1.0 - a)]


def nest(point: FloatArr, bounds: dict[float, tuple[FloatArr, FloatArr]]) -> dict[float, tuple[FloatArr, FloatArr]]:
    """Enforce lo_95 <= ... <= lo_50 <= point <= hi_50 <= ... <= hi_95 by outward clipping."""
    out: dict[float, tuple[FloatArr, FloatArr]] = {}
    lo_prev, hi_prev = point, point
    for lv in sorted(bounds):
        lo, hi = bounds[lv]
        lo_prev = np.minimum(lo, lo_prev)
        hi_prev = np.maximum(hi, hi_prev)
        out[lv] = (lo_prev, hi_prev)
    return out
