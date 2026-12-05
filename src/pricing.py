"""Bond discounting: price <-> yield for a plain bullet bond (vectorised).

Conventions (documented assumptions, see docs/TECHNICAL_NOTES.md):
* Bullet bond, fixed coupon ``coupon_pct`` (% of face per year) paid ``freq`` times a year,
  last coupon + face at ``tenor`` years. Coupon dates are counted back from maturity in
  steps of ``1/freq``; only strictly future dates (t > 0) are paid.
* Discounting is periodic compounding: ``df(t) = (1 + y/freq) ** (-freq * t)``.
* ``pricing.price_convention``: ``dirty`` (default) = full price per ``face``; ``clean`` = full
  price minus accrued interest. Accrued = coupon per period x elapsed fraction of the current
  period, with year fractions Actual/365.25 (from the maturity date) -- no business-day calendar
  or ACT/ACT, 30/360 day counts. Accrued does not depend on yield, so monotonicity is kept.

Closed form used in production (r = y/f, T = tenor, K = ceil(f*T) remaining coupons)::

    price = F * (1+r)^(-f*T) * (1 + c/(100 f) * A),   A = sum_{k<K} (1+r)^k = ((1+r)^K - 1) / r

because coupon k is paid at f*t_k = f*T - k periods. ``A`` is evaluated with expm1/log1p so it
stays exact as r -> 0 (limit K). This is O(1) per bond instead of O(f*T) for the explicit
cash-flow sum (kept as :func:`price_from_yield_cashflows`, the tested reference).

Because every cash flow is non-negative, price is strictly decreasing in yield, which is
what makes "higher yield => lower price" hold by construction everywhere downstream. For yields
>= 0 no price exceeds the undiscounted sum of the remaining cash flows (tested); the configured
lower yield bound may be negative, where that bound does not apply.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.config import PricingConfig

FloatArr = NDArray[np.float64]


def _as_arrays(*xs: object) -> list[FloatArr]:
    arrs = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64) for x in xs])
    return [np.ascontiguousarray(a, dtype=np.float64).ravel() for a in arrs]


def _clean_inputs(y: object, coupon_pct: object, tenor: object, cfg: PricingConfig) -> list[FloatArr]:
    """Broadcast, then clip yield to bounds, floor coupon at 0 and clip tenor to range."""
    yv, cv, tv = _as_arrays(y, coupon_pct, tenor)
    lo, hi = cfg.yield_bounds
    yv = np.clip(np.nan_to_num(yv, nan=0.0), lo, hi)
    cv = np.clip(np.nan_to_num(cv, nan=0.0), 0.0, None)
    tv = np.clip(np.nan_to_num(tv, nan=cfg.min_tenor_years), cfg.min_tenor_years, cfg.max_tenor_years)
    return [yv, cv, tv]


def accrued_interest(coupon_pct: object, tenor: object, cfg: PricingConfig) -> FloatArr:
    """Accrued interest per ``face`` since the last coupon date (0 on a coupon date).

    Coupon dates are counted back from maturity in ``1/freq`` steps, so the elapsed fraction of
    the current period is ``ceil(f*T) - f*T``.
    """
    _, cv, tv = _clean_inputs(0.0, coupon_pct, tenor, cfg)
    f = float(cfg.coupon_frequency)
    elapsed = np.ceil(tv * f) - tv * f
    return cfg.face_value * cv / (100.0 * f) * elapsed


def _convention(full: FloatArr, coupon_pct: object, tenor: object, cfg: PricingConfig) -> FloatArr:
    """Full price -> configured quote convention, floored at ``min_price``."""
    if cfg.price_convention == "clean":
        full = full - accrued_interest(coupon_pct, tenor, cfg)
    return np.maximum(full, cfg.min_price)


def price_from_yield(y: object, coupon_pct: object, tenor: object, cfg: PricingConfig) -> FloatArr:
    """Full price per ``cfg.face_value`` for yield ``y`` (decimal), coupon (%), tenor (years).

    Inputs broadcast; outputs are a flat float64 array. Tenor is clipped to the configured
    range, coupon floored at 0 and yield clipped to ``cfg.yield_bounds`` so the result is
    always finite and strictly positive.
    """
    yv, cv, tv = _clean_inputs(y, coupon_pct, tenor, cfg)
    f = float(cfg.coupon_frequency)
    log_g = np.log1p(yv / f)                      # log(1 + r)
    n_cpn = np.ceil(tv * f)                       # coupons still to be paid (t > 0)
    r = yv / f
    safe_r = np.where(r == 0.0, 1.0, r)
    annuity = np.where(r == 0.0, n_cpn, np.expm1(n_cpn * log_g) / safe_r)
    discount = np.exp(-f * tv * log_g)
    price = cfg.face_value * discount * (1.0 + cv / (100.0 * f) * annuity)
    return _convention(price, cv, tv, cfg)


def price_from_yield_cashflows(y: object, coupon_pct: object, tenor: object, cfg: PricingConfig) -> FloatArr:
    """Reference implementation: explicit sum over every remaining cash flow (O(f*T) per bond).

    Kept for tests (closed form == explicit sum) and for the before/after benchmark.
    """
    yv, cv, tv = _clean_inputs(y, coupon_pct, tenor, cfg)
    f = float(cfg.coupon_frequency)
    n_max = int(np.ceil(cfg.max_tenor_years * f)) + 1
    k = np.arange(n_max, dtype=np.float64)
    times = tv[:, None] - k[None, :] / f  # coupon times counted back from maturity
    paid = times > 0
    log_base = np.log1p(yv / f)[:, None]
    df = np.exp(-f * np.where(paid, times, 0.0) * log_base)
    coupons = (cv / 100.0 * cfg.face_value / f)[:, None] * np.where(paid, df, 0.0)
    redemption = cfg.face_value * np.exp(-f * tv * np.log1p(yv / f))
    return _convention(coupons.sum(axis=1) + redemption, cv, tv, cfg)


def yield_from_price(price: object, coupon_pct: object, tenor: object, cfg: PricingConfig) -> FloatArr:
    """Invert :func:`price_from_yield` by vectorised bisection (robust, monotone, no derivatives).

    Prices that imply a yield outside ``cfg.yield_bounds`` are mapped to the nearest bound.
    Non-finite or non-positive prices yield NaN (callers treat them as invalid labels).
    """
    pv, cv, tv = _as_arrays(price, coupon_pct, tenor)
    lo = np.full_like(pv, cfg.yield_bounds[0])
    hi = np.full_like(pv, cfg.yield_bounds[1])
    for _ in range(cfg.solver_iterations):
        mid = 0.5 * (lo + hi)
        too_cheap = price_from_yield(mid, cv, tv, cfg) > pv  # model price too high => raise yield
        lo = np.where(too_cheap, mid, lo)
        hi = np.where(too_cheap, hi, mid)
    out = 0.5 * (lo + hi)
    out[~np.isfinite(pv) | (pv <= 0)] = np.nan
    return out
