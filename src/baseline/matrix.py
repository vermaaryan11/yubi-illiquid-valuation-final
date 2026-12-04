"""Matrix-pricing baseline.

Spread estimate = recency-weighted median spread of point-in-time comparables in the
finest bucket (rating bucket x tenor bucket x sector) that holds at least
``features.min_comparables`` comparables, widening to coarser buckets otherwise (the
hierarchy is ``features.comparable_levels``; computed in :mod:`src.features.builders`).
Predicted yield = market level + spread; price via the tested discounting function.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig
from src.model.target import from_spread

FloatArr = NDArray[np.float64]


def baseline_target(x: pd.DataFrame, cfg: AppConfig) -> FloatArr:
    """Baseline point estimate in model-target space (NaN where no comparables exist)."""
    return from_spread(x, x["comp_spread"].to_numpy(np.float64), cfg)
