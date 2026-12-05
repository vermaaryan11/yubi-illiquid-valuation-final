"""Own-last-trade route: carry a bond's own recent trade forward to the valuation date.

A model that only looks at *other* bonds ignores the strongest evidence for a bond that did
trade recently: its own last price. When the same bond traded at most
``last_trade.max_age_days`` before ``t`` (a strictly earlier date, so a row never sees its own
label), its spread over the market level is carried to ``t``::

    target_t = from_spread(x_t, spread_prev)      (spread target: target_t = spread_prev)

so the price moves with the market level and is recomputed at the current tenor (pull to par).
In cross-sectional data the market level is 0 and this is "same yield as last time". The point is
anchored on the observed last price: it is multiplied by ``k = price_prev / P(y_prev, T_prev)``,
which is 1 whenever the previous yield round-trips, and keeps the carried price on the observed one
when that yield was clipped to ``pricing.yield_bounds`` (prices the pricing convention cannot
reach, e.g. a monthly payer days before maturity under an annual schedule); such rows are low
confidence, and clipped pairs are left out of the calibration.

Interval: split conformal on earlier repeat trades of labelled bonds. The carry has no fitted
parameters, so every labelled (earlier trade, later trade) pair dated before the evaluated slice
is a valid calibration point::

    score = |target - carried| / sqrt(age_days)   (a spread random walk: sd grows like sqrt(age))
    qhat  = ceil((n+1)(1-alpha))-th smallest score
    C     = carried +/- qhat * sqrt(age_days)

With fewer than ``last_trade.min_calibration_n`` pairs (e.g. two days of data, or one row per
bond) the carried point keeps the width of the row's calibrated model interval, shifted to the
carried price. That is conservative: it reflects cross-sectional error, not one bond's move.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig
from src.conformal.cqr import conformal_qhat
from src.model.target import from_spread, is_decreasing, to_price, to_target
from src.pricing import price_from_yield
from src.uncertainty.ood import widen

FloatArr = NDArray[np.float64]
BoolArr = NDArray[np.bool_]
Bounds = dict[float, tuple[FloatArr, FloatArr]]


@dataclass(frozen=True)
class OwnTrade:
    """Per query row: the bond's own last trade (NaN where none within the age limit)."""

    spread: FloatArr
    price: FloatArr
    age_days: FloatArr
    yld: FloatArr       # yield implied by that trade (possibly clipped to the bounds)
    tenor: FloatArr     # tenor at that trade
    coupon: FloatArr

    def anchor(self, cfg: AppConfig) -> FloatArr:
        """``price_prev / P(y_prev, T_prev)``: 1 when the yield round-trips, else the correction."""
        model_prev = price_from_yield(np.nan_to_num(self.yld), np.nan_to_num(self.coupon),
                                      np.nan_to_num(self.tenor, nan=1.0), cfg.pricing)
        return np.where(np.isfinite(self.price), self.price / model_prev, np.nan)

    def clipped(self, cfg: AppConfig) -> NDArray[np.bool_]:
        """Previous yield sits on a configured yield bound (price outside the reachable range)."""
        lo, hi = cfg.pricing.yield_bounds
        tol = 1e-9
        return np.isfinite(self.yld) & ((self.yld <= lo + tol) | (self.yld >= hi - tol))


def own_last_trade(q_bond: pd.Series, q_day: pd.Series, h: pd.DataFrame, max_age_days: int) -> OwnTrade:
    """Same bond's most recent labelled history row dated strictly before each query.

    ``h`` is a :class:`~src.features.builders.History` frame (``bond_id, day, spread, price``),
    already in canonical (day, bond_id, _row) order, so ties resolve independently of row order.
    """
    n = len(q_bond)
    cols = ["spread", "price", "yield", "tenor_years", "coupon"]
    hh = h.loc[np.isfinite(h["spread"].to_numpy(np.float64)), ["bond_id", "day", *cols]]
    if n == 0 or hh.empty:
        return OwnTrade(*(np.full(n, np.nan) for _ in range(6)))
    left = pd.DataFrame({"bond_id": q_bond.astype(str).to_numpy(),
                         "day": q_day.to_numpy(np.int64), "_pos": np.arange(n)})
    right = pd.DataFrame({"bond_id": hh["bond_id"].astype(str).to_numpy(), "day": hh["day"].to_numpy(np.int64),
                          "prev_day": hh["day"].to_numpy(np.int64),
                          **{c: hh[c].to_numpy(np.float64) for c in cols}})
    m = pd.merge_asof(left.sort_values("day", kind="mergesort"), right.sort_values("day", kind="mergesort"),
                      on="day", by="bond_id", allow_exact_matches=False, direction="backward")
    m = m.sort_values("_pos", kind="mergesort")
    age = (m["day"] - m["prev_day"]).to_numpy(np.float64)
    keep = np.isfinite(age) & (age <= max_age_days)
    v = {c: np.where(keep, m[c].to_numpy(np.float64), np.nan) for c in cols}
    return OwnTrade(spread=v["spread"], price=v["price"], age_days=np.where(keep, age, np.nan),
                    yld=v["yield"], tenor=v["tenor_years"], coupon=v["coupon"])


@dataclass(frozen=True)
class CarryCalibration:
    """Conformal margins of the carried trade per nominal level (+inf when uncalibrated)."""

    n: int = 0
    qhat: dict[float, float] = field(default_factory=dict)

    def calibrated(self, levels: list[float]) -> bool:
        """True when every level has a finite margin."""
        return all(math.isfinite(self.qhat.get(lv, math.inf)) for lv in levels)


def carry_scores(h: pd.DataFrame, cfg: AppConfig) -> FloatArr:
    """|target - carried target| / sqrt(age) for labelled rows with an earlier own trade."""
    own = own_last_trade(h["bond_id"], h["day"], h, cfg.last_trade.max_age_days)
    lo, hi = cfg.pricing.yield_bounds
    y_now = h["yield"].to_numpy(np.float64)
    ok = np.isfinite(own.spread) & ~own.clipped(cfg) & (y_now > lo + 1e-9) & (y_now < hi - 1e-9)
    if not ok.any():
        return np.array([], dtype=np.float64)
    rows = h[ok]
    t_true = to_target(rows, rows["price"].to_numpy(np.float64), cfg)
    t_carry = from_spread(rows, own.spread[ok], cfg)
    s = np.abs(t_true - t_carry) / np.sqrt(own.age_days[ok])
    return s[np.isfinite(s)]


def calibrate_carry(h: pd.DataFrame, cfg: AppConfig) -> CarryCalibration:
    """Split-conformal margins from earlier repeat trades (needs ``min_calibration_n`` pairs)."""
    if not cfg.last_trade.enabled:
        return CarryCalibration()
    s = carry_scores(h, cfg)
    enough = len(s) >= cfg.last_trade.min_calibration_n
    return CarryCalibration(n=len(s), qhat={lv: conformal_qhat(s, 1.0 - lv) if enough else math.inf
                                            for lv in cfg.conformal.levels})


@dataclass(frozen=True)
class CarryOut:
    """Carried point/bounds in price space, usable rows, calibrated rows, clipped-yield rows."""

    point: FloatArr
    bounds: Bounds
    ok: BoolArr
    calibrated: BoolArr
    clipped: BoolArr
    own: OwnTrade


def carry_branch(x: pd.DataFrame, h: pd.DataFrame, cal: CarryCalibration, cfg: AppConfig,
                 widen_f: FloatArr, ref_point: FloatArr, ref_bounds: Bounds, ref_ok: BoolArr) -> CarryOut:
    """Price ``x`` rows by their own last trade; ``ref_*`` (model, else baseline) lends its width.

    Calibrated: ``carried +/- qhat * sqrt(age)`` in target space, OOD-widened like the model.
    Uncalibrated: the reference price interval shifted by ``carried - reference point``.
    """
    levels = cfg.conformal.levels
    n = len(x)
    own = own_last_trade(x["bond_id"], x["day"], h, cfg.last_trade.max_age_days)
    has = np.isfinite(own.spread) & np.isfinite(x["market_level"].to_numpy(np.float64)) & cfg.last_trade.enabled
    t_c = np.where(has, from_spread(x, np.where(has, own.spread, 0.0), cfg), np.nan)
    k = np.where(has, own.anchor(cfg), np.nan)  # 1 unless the previous yield was clipped
    point = np.where(has, k * to_price(x, np.where(has, t_c, 0.0), cfg), np.nan)
    calibrated = cal.calibrated(levels)
    bounds: Bounds = {}
    ok = has & np.isfinite(point)
    if calibrated:
        sq = np.sqrt(np.where(has, own.age_days, 1.0))
        for lv in levels:
            lo, hi = widen(t_c, t_c - cal.qhat[lv] * sq, t_c + cal.qhat[lv] * sq, widen_f)
            p_lo = np.where(has, k * to_price(x, np.where(has, lo, 0.0), cfg), np.nan)
            p_hi = np.where(has, k * to_price(x, np.where(has, hi, 0.0), cfg), np.nan)
            bounds[lv] = (p_hi, p_lo) if is_decreasing(cfg) else (p_lo, p_hi)
    else:
        shift = point - ref_point
        ok &= ref_ok
        for lv in levels:
            bounds[lv] = (ref_bounds[lv][0] + shift, ref_bounds[lv][1] + shift)
    for lo, hi in bounds.values():
        ok &= np.isfinite(lo) & np.isfinite(hi)
    return CarryOut(point=point, bounds=bounds, ok=ok, calibrated=np.full(n, calibrated),
                    clipped=has & own.clipped(cfg), own=own)
