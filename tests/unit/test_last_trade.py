"""Own-last-trade route: point-in-time lookup, anchoring, calibration and routing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import level_label
from src.evaluation.metrics import coverage
from src.model.last_trade import calibrate_carry, carry_scores, own_last_trade
from src.pipeline import evaluate
from tests.conftest import fast_cfg, repeat_trades, static_of

ALLOW = {"split.bond_policy": "allow"}  # held-out rows may be bonds that traded before (the realistic case)


def _hist(rows: list[tuple[str, int, float, float]]) -> pd.DataFrame:
    """Minimal History frame: (bond_id, day, spread, price) + market level / yield / tenor / coupon."""
    h = pd.DataFrame(rows, columns=["bond_id", "day", "spread", "price"])
    return h.assign(**{"market_level": 0.06, "yield": h["spread"] + 0.06, "tenor_years": 3.0, "coupon": 8.0})


def test_own_last_trade_is_strictly_earlier_same_bond_and_recent() -> None:
    h = _hist([("A", 10, 0.010, 99.0), ("A", 20, 0.020, 98.0), ("B", 19, 0.030, 97.0), ("A", 25, 0.040, 96.0)])
    q_bond = pd.Series(["A", "A", "B", "C", "A"])
    q_day = pd.Series([25, 21, 50, 25, 100])
    own = own_last_trade(q_bond, q_day, h, max_age_days=30)
    # A@25 sees A@20 (never its own same-day row); A@21 sees A@20; B@50 is 31 days old -> none;
    # C never traded; A@100 is 75 days after A@25 -> none.
    np.testing.assert_allclose(own.spread, [0.020, 0.020, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(own.age_days, [5, 1, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(own.price, [98.0, 98.0, np.nan, np.nan, np.nan])


def test_calibration_needs_enough_repeat_trades() -> None:
    cfg = fast_cfg()
    h = _hist([("A", 1, 0.01, 99.0), ("A", 2, 0.011, 98.9)])
    cal = calibrate_carry(h, cfg)
    assert cal.n == 1 and not cal.calibrated(cfg.conformal.levels)   # 1 pair < min_calibration_n
    assert len(carry_scores(h, cfg)) == 1
    off = calibrate_carry(h, fast_cfg(**{"last_trade.enabled": False}))
    assert off.n == 0 and not off.calibrated(cfg.conformal.levels)


def test_routes_repeat_trades_beats_model_and_covers() -> None:
    """Persistent bond effects: the carried trade is far better than the model, and calibrated."""
    cfg = fast_cfg(**ALLOW)
    res = evaluate(cfg, static_of(cfg, repeat_trades(cfg)))
    assert res.truth is not None and res.engine is not None
    p, y = res.predictions, res.truth
    assert res.engine.carry.calibrated(cfg.conformal.levels) and res.engine.carry.n >= 30
    routed = (p["method"] == "last_trade").to_numpy()
    assert routed.sum() >= 100
    err_c = np.abs(p["point"].to_numpy() - y)[routed]
    err_m = np.abs(p["model_point"].to_numpy() - y)[routed]
    assert err_c.mean() < 0.5 * np.nanmean(err_m)
    assert (p.loc[routed, "confidence_flag"] != "medium").all()   # calibrated -> high (or low if OOD)
    for lv in cfg.conformal.levels:
        lab = level_label(lv)
        cov = coverage(y[routed], p[f"lo_{lab}"].to_numpy()[routed], p[f"hi_{lab}"].to_numpy()[routed])
        assert abs(cov - lv) <= 3 * np.sqrt(lv * (1 - lv) / routed.sum()) + 0.03, (lv, cov)


def test_uncalibrated_carry_borrows_model_width_and_is_medium() -> None:
    cfg = fast_cfg(**{**ALLOW, "last_trade.min_calibration_n": 10**6})
    res = evaluate(cfg, static_of(cfg, repeat_trades(cfg, n_bonds=300)))
    p = res.predictions
    routed = p["method"] == "last_trade"
    assert routed.any() and not res.engine.carry.calibrated(cfg.conformal.levels)  # type: ignore[union-attr]
    assert set(p.loc[routed, "confidence_flag"]) <= {"medium", "low"}
    w_c = (p.loc[routed, "hi_90"] - p.loc[routed, "lo_90"]).mean()
    assert w_c > 0


def test_disabled_route_never_fires() -> None:
    cfg = fast_cfg(**{**ALLOW, "last_trade.enabled": False})
    res = evaluate(cfg, static_of(cfg, repeat_trades(cfg, n_bonds=300)))
    assert (res.predictions["method"] != "last_trade").all()
