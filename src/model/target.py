"""Target-space transforms (``model.target_space``: spread | yield | log_price).

Spread and yield spaces are *decreasing* maps to price (higher yield => lower price by
construction of :func:`src.pricing.price_from_yield`); log_price is increasing. Interval
end-points are swapped accordingly when converting to price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig
from src.pricing import price_from_yield, yield_from_price

FloatArr = NDArray[np.float64]


def is_decreasing(cfg: AppConfig) -> bool:
    """True when larger target values mean lower prices."""
    return cfg.model.target_space != "log_price"


def to_target(x: pd.DataFrame, price: FloatArr, cfg: AppConfig) -> FloatArr:
    """Observed prices -> model target for rows ``x`` (needs coupon, tenor, market_level)."""
    if cfg.model.target_space == "log_price":
        return np.log(np.asarray(price, dtype=np.float64))
    y = yield_from_price(price, x["coupon"], x["tenor_years"], cfg.pricing)
    if cfg.model.target_space == "yield":
        return y
    return y - x["market_level"].to_numpy(np.float64)


def from_spread(x: pd.DataFrame, spread: FloatArr, cfg: AppConfig) -> FloatArr:
    """Comparable spread -> model target (used by the matrix baseline)."""
    y = x["market_level"].to_numpy(np.float64) + spread
    if cfg.model.target_space == "spread":
        return np.asarray(spread, dtype=np.float64)
    if cfg.model.target_space == "yield":
        return y
    return np.log(price_from_yield(y, x["coupon"], x["tenor_years"], cfg.pricing))


def to_price(x: pd.DataFrame, t: FloatArr, cfg: AppConfig) -> FloatArr:
    """Model target -> price (finite, >= ``pricing.min_price``)."""
    t = np.asarray(t, dtype=np.float64)
    if cfg.model.target_space == "log_price":
        return np.maximum(np.exp(np.clip(t, -50, 50)), cfg.pricing.min_price)
    y = t if cfg.model.target_space == "yield" else t + x["market_level"].to_numpy(np.float64)
    return price_from_yield(y, x["coupon"], x["tenor_years"], cfg.pricing)
