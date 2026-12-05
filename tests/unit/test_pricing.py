"""Discounting function: par identity, zero-coupon closed form, round-trip, monotonicity."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from src.config import AppConfig
from tests.conftest import fast_cfg

CFG: AppConfig = fast_cfg()
P = CFG.pricing


def test_par_bond_prices_at_face_on_coupon_date() -> None:
    from src.pricing import price_from_yield

    for tenor in (1.0, 5.0, 10.0):
        assert abs(price_from_yield(0.08, 8.0, tenor, P)[0] - P.face_value) < 1e-9


def test_zero_coupon_closed_form() -> None:
    from src.pricing import price_from_yield

    got = price_from_yield(0.07, 0.0, 3.5, P)[0]
    f = P.coupon_frequency
    assert abs(got - P.face_value * (1 + 0.07 / f) ** (-f * 3.5)) < 1e-9


def test_invalid_price_gives_nan_yield() -> None:
    from src.pricing import yield_from_price

    y = yield_from_price([np.nan, 0.0, -5.0, 100.0], 8.0, 5.0, P)
    assert np.isnan(y[:3]).all() and np.isfinite(y[3])


@settings(derandomize=True, max_examples=200, deadline=None)
@given(
    y=st.floats(-0.01, 0.5), c=st.floats(0.0, 20.0), t=st.floats(0.05, 35.0),
)
def test_round_trip_yield(y: float, c: float, t: float) -> None:
    from src.pricing import price_from_yield, yield_from_price

    p = price_from_yield(y, c, t, P)
    assert abs(yield_from_price(p, c, t, P)[0] - y) < 1e-6


@settings(derandomize=True, max_examples=300, deadline=None)
@given(
    y=st.one_of(st.just(0.0), st.floats(-0.02, 1.0), st.floats(-1e-9, 1e-9)),
    c=st.floats(0.0, 25.0), t=st.floats(0.0, 45.0), freq=st.sampled_from([1, 2, 4, 12]),
    conv=st.sampled_from(["dirty", "clean"]),
)
def test_closed_form_equals_cashflow_sum(y: float, c: float, t: float, freq: int, conv: str) -> None:
    """Production closed-form annuity == explicit cash-flow reference (incl. r -> 0), both conventions."""
    from src.pricing import price_from_yield, price_from_yield_cashflows

    p = P.model_copy(update={"coupon_frequency": freq, "price_convention": conv})
    fast, ref = price_from_yield(y, c, t, p)[0], price_from_yield_cashflows(y, c, t, p)[0]
    assert abs(fast - ref) <= 1e-9 * max(1.0, ref)


@settings(derandomize=True, max_examples=200, deadline=None)
@given(
    y=st.floats(-0.015, 0.9), dy=st.floats(1e-4, 0.1), c=st.floats(0.0, 20.0), t=st.floats(0.01, 40.0),
)
def test_price_strictly_decreasing_and_positive(y: float, dy: float, c: float, t: float) -> None:
    from src.pricing import price_from_yield

    p1, p2 = price_from_yield([y, min(y + dy, P.yield_bounds[1])], c, t, P)
    assert p1 > 0 and p2 > 0 and p2 <= p1


@settings(derandomize=True, max_examples=300, deadline=None)
@given(y=st.floats(0.0, 1.0), c=st.floats(0.0, 25.0), t=st.floats(0.003, 40.0), freq=st.sampled_from([1, 2, 4, 12]))
def test_price_never_exceeds_undiscounted_cashflows(y: float, c: float, t: float, freq: int) -> None:
    """For yields >= 0 the full price is at most face + every remaining coupon (no discounting)."""
    from src.pricing import price_from_yield

    p = P.model_copy(update={"coupon_frequency": freq})
    undiscounted = p.face_value * (1.0 + c / (100.0 * freq) * np.ceil(t * freq))
    assert price_from_yield(y, c, t, p)[0] <= undiscounted * (1 + 1e-12)


def test_accrued_interest_and_clean_price() -> None:
    """Accrued is 0 on a coupon date, c/f x elapsed fraction between dates; clean = dirty - accrued."""
    from src.pricing import accrued_interest, price_from_yield

    semi = P.model_copy(update={"coupon_frequency": 2})
    assert abs(accrued_interest(8.0, 3.0, semi)[0]) < 1e-12                  # on a coupon date
    assert abs(accrued_interest(8.0, 2.75, semi)[0] - 4.0 * 0.5) < 1e-9      # half a period elapsed
    clean = semi.model_copy(update={"price_convention": "clean"})
    for t in (0.3, 2.75, 9.9):
        d, c = price_from_yield(0.07, 8.0, t, semi)[0], price_from_yield(0.07, 8.0, t, clean)[0]
        assert abs(d - c - accrued_interest(8.0, t, semi)[0]) < 1e-9


def test_clean_price_is_continuous_across_a_coupon_date() -> None:
    """The full price drops by the coupon when it is paid; the clean price does not jump."""
    from src.pricing import price_from_yield

    eps = 1e-6
    clean = P.model_copy(update={"price_convention": "clean"})
    before, after = 3.0 + eps, 3.0 - eps   # tenor just before / just after a coupon is paid
    d_jump = price_from_yield(0.07, 8.0, before, P)[0] - price_from_yield(0.07, 8.0, after, P)[0]
    c_jump = price_from_yield(0.07, 8.0, before, clean)[0] - price_from_yield(0.07, 8.0, after, clean)[0]
    assert abs(d_jump - 8.0) < 1e-3 and abs(c_jump) < 1e-3


@settings(derandomize=True, max_examples=200, deadline=None)
@given(y=st.floats(0.0, 0.3), c=st.floats(0.0, 15.0), t=st.floats(0.1, 30.0))
def test_round_trip_yield_clean(y: float, c: float, t: float) -> None:
    from src.pricing import price_from_yield, yield_from_price

    clean = P.model_copy(update={"price_convention": "clean"})
    p = price_from_yield(y, c, t, clean)
    if p[0] > clean.min_price:   # below the floor the yield is not identifiable
        assert abs(yield_from_price(p, c, t, clean)[0] - y) < 1e-6
