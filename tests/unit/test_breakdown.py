"""Held-out breakdowns (bp errors, buckets, bootstrap, PIT) and the rate-shock stress test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import level_label
from src.evaluation.breakdown import bootstrap_report, pit_bins, staleness_labels, yield_errors_bp
from src.evaluation.stress import rate_shock
from src.pricing import price_from_yield
from tests.conftest import fast_cfg

CFG = fast_cfg()


def _frame(n: int = 400, seed: int = 0) -> tuple[np.ndarray, pd.DataFrame]:
    """Truth drawn from the predicted distribution itself (a perfectly calibrated forecast)."""
    rng = np.random.default_rng(seed)
    c, t = rng.uniform(5, 10, n), rng.uniform(0.5, 10, n)
    y_pt = rng.uniform(0.06, 0.10, n)
    sd = 0.004
    df = pd.DataFrame({"coupon": c, "tenor_years": t, "method": "model",
                       "point": price_from_yield(y_pt, c, t, CFG.pricing)})
    z = {0.5: 0.6745, 0.8: 1.2816, 0.9: 1.6449, 0.95: 1.96}
    for lv in CFG.conformal.levels:
        df[f"lo_{level_label(lv)}"] = price_from_yield(y_pt + z[lv] * sd, c, t, CFG.pricing)
        df[f"hi_{level_label(lv)}"] = price_from_yield(y_pt - z[lv] * sd, c, t, CFG.pricing)
    truth = price_from_yield(y_pt + rng.normal(0, sd, n), c, t, CFG.pricing)
    return truth, df


def test_staleness_buckets() -> None:
    lab = staleness_labels(np.array([0, 7, 8, 30, 31, 200, np.nan]), [7, 30, 90, 180])
    assert [s.split(":")[1] for s in lab] == ["<=7d", "<=7d", "7-30d", "7-30d", "30-90d", ">180d", "missing"]


def test_yield_errors_zero_for_exact_points() -> None:
    y, df = _frame()
    rec = yield_errors_bp(df["point"].to_numpy(), df, CFG)
    assert rec["n"] == len(df) and rec["mae_bp"] < 1e-6
    shifted = yield_errors_bp(y, df, CFG)
    assert 20 < shifted["mae_bp"] < 50   # sd 40 bp => mean |error| ~ 32 bp


def test_pit_bins_flat_for_calibrated_forecast() -> None:
    y, df = _frame(n=4000)
    bins = pit_bins(y, df, CFG)
    assert abs(sum(b["observed"] for b in bins) - 1.0) < 1e-12
    assert abs(sum(b["expected"] for b in bins) - 1.0) < 1e-12
    for b in bins:
        assert abs(b["observed"] - b["expected"]) <= 3 * np.sqrt(b["expected"] * (1 - b["expected"]) / len(y))


def test_bootstrap_is_seeded_and_brackets_the_estimate() -> None:
    y, df = _frame()
    a = bootstrap_report(y, df, df["point"].to_numpy() + 0.1, CFG)
    b = bootstrap_report(y, df, df["point"].to_numpy() + 0.1, CFG)
    assert a == b and a["resamples"] == CFG.evaluation.bootstrap_resamples
    mae = float(np.mean(np.abs(df["point"].to_numpy() - y)))
    lo, hi = a["mae_model"]  # type: ignore[misc]
    assert lo <= mae <= hi
    off = bootstrap_report(y, df, None, fast_cfg(**{"evaluation.bootstrap_resamples": 0}))
    assert off == {"resamples": 0}


def test_rate_shock_moves_prices_against_rates_and_keeps_bp_width() -> None:
    _, df = _frame()
    rep = rate_shock(df, CFG)
    assert rep["n"] == len(df) and rep["mean_modified_duration"] > 0  # type: ignore[operator]
    by = {s["shift_bp"]: s for s in rep["shocks"]}  # type: ignore[union-attr]
    assert by[100]["portfolio_value_change_pct"] < 0 < by[-100]["portfolio_value_change_pct"]
    assert all(s["every_price_moves_against_rates"] for s in by.values())
    # convexity: a fall in rates gains more than the same rise loses
    assert by[-100]["portfolio_value_change_pct"] > -by[100]["portfolio_value_change_pct"]
    # higher yields => shorter duration => narrower price interval for the same bp width
    assert by[100]["mean_width_90_after"] < by[100]["mean_width_90_before"]
