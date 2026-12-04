"""Fallback intervals and stage guards. A bad row must never crash the run.

Chain per row: model -> baseline -> fallback.
* ``fallback`` with a usable tenor: centre yield = median labelled yield (or the bond's own
  coupon rate if there is no labelled data), +/- ``fallback_yield_halfwidth[level]``.
* ``fallback`` without a usable tenor (e.g. unparseable maturity): price = face value
  +/- ``fallback_price_band[level]`` x face.
Fallback rows are always ``confidence_flag = low``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TypeVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig, level_key
from src.pricing import price_from_yield

FloatArr = NDArray[np.float64]
T = TypeVar("T")
log = logging.getLogger(__name__)


def guarded(stage: str, fn: Callable[[], T], default: T) -> T:
    """Run ``fn``; on any exception log it and return ``default`` (stage-level isolation)."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - deliberate: isolate stage failures
        log.warning("stage '%s' failed (%s: %s); using fallback", stage, type(exc).__name__, exc)
        return default


def fallback_prices(
    x: pd.DataFrame, center_yield: float | None, cfg: AppConfig
) -> tuple[FloatArr, dict[float, tuple[FloatArr, FloatArr]]]:
    """Point and per-level (lo, hi) prices for fallback rows ``x``."""
    u, p = cfg.uncertainty, cfg.pricing
    n = len(x)
    coupon = x["coupon"].to_numpy(np.float64) if "coupon" in x else np.zeros(n)
    tenor = x["tenor_raw"].to_numpy(np.float64) if "tenor_raw" in x else np.full(n, np.nan)
    has_tenor = np.isfinite(tenor)
    tenor_c = np.clip(np.nan_to_num(tenor, nan=p.min_tenor_years), p.min_tenor_years, p.max_tenor_years)
    c = np.nan_to_num(coupon, nan=0.0)
    y0 = np.full(n, center_yield) if center_yield is not None and np.isfinite(center_yield) else c / 100.0
    point = np.where(has_tenor, price_from_yield(y0, c, tenor_c, p), p.face_value)
    bands: dict[float, tuple[FloatArr, FloatArr]] = {}
    for lv in cfg.conformal.levels:
        hw = u.fallback_yield_halfwidth[level_key(lv)]
        band = u.fallback_price_band[level_key(lv)]
        lo_y = price_from_yield(y0 + hw, c, tenor_c, p)
        hi_y = price_from_yield(y0 - hw, c, tenor_c, p)
        lo_b = np.full(n, max(p.face_value * (1 - band), p.min_price))
        hi_b = np.full(n, p.face_value * (1 + band))
        bands[lv] = (np.where(has_tenor, lo_y, lo_b), np.where(has_tenor, hi_y, hi_b))
    return point, bands
