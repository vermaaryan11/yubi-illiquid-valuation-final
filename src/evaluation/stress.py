"""Rate-shock stress test on the priced bonds (``evaluation.rate_shocks_bp``).

Each priced bond's point and ~90% bounds are converted to yields, moved in parallel by the
shock and repriced with the same discounting function. The model works in spread over the market
level, so a rate shock moves the level and leaves spreads (and the interval width in bp)
unchanged; the price width changes only through duration and convexity. A credit-spread
widening of the same size gives the same yield move here (yield = level + spread).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import AppConfig, level_label
from src.pricing import price_from_yield, yield_from_price


def rate_shock(df: pd.DataFrame, cfg: AppConfig) -> dict[str, object]:
    """Price / interval response of non-fallback priced rows to parallel yield shocks."""
    p = cfg.pricing
    rows = df[(df["method"] != "fallback") & np.isfinite(df["coupon"]) & np.isfinite(df["tenor_years"])]
    if rows.empty or not cfg.evaluation.rate_shocks_bp:
        return {"n": 0}
    lv = min(cfg.conformal.levels, key=lambda v: abs(v - 0.9))
    lab = level_label(lv)
    c, t = rows["coupon"].to_numpy(np.float64), rows["tenor_years"].to_numpy(np.float64)
    p0 = rows["point"].to_numpy(np.float64)
    lo0, hi0 = rows[f"lo_{lab}"].to_numpy(np.float64), rows[f"hi_{lab}"].to_numpy(np.float64)
    y0 = yield_from_price(p0, c, t, p)
    y_lo_price, y_hi_price = yield_from_price(lo0, c, t, p), yield_from_price(hi0, c, t, p)
    bp = 1e-4
    dur = (price_from_yield(y0 - bp, c, t, p) - price_from_yield(y0 + bp, c, t, p)) / (2.0 * p0 * bp)
    shocks = []
    for s in cfg.evaluation.rate_shocks_bp:
        dy = s * bp
        p1 = price_from_yield(y0 + dy, c, t, p)
        lo1, hi1 = price_from_yield(y_lo_price + dy, c, t, p), price_from_yield(y_hi_price + dy, c, t, p)
        shocks.append({
            "shift_bp": s,
            "mean_price_change": float(np.mean(p1 - p0)),
            "mean_pct_change": float(np.mean((p1 - p0) / p0) * 100.0),
            "portfolio_value_change_pct": float((p1.sum() - p0.sum()) / p0.sum() * 100.0),
            "duration_estimate_pct": float(-np.mean(dur) * dy * 100.0),
            f"mean_width_{lab}_before": float(np.mean(hi0 - lo0)),
            f"mean_width_{lab}_after": float(np.mean(hi1 - lo1)),
            "every_price_moves_against_rates": bool(np.all(np.sign(p1 - p0) == -np.sign(s))) if s else True,
        })
    return {"n": int(len(rows)), "level": lab, "mean_modified_duration": float(np.mean(dur)), "shocks": shocks}
