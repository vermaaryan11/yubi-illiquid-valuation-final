"""Point-in-time comparables: strict-before semantics, window cap, loop == vectorised."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from src.features.comparables import pit_group_stats, weighted_median_rows


def test_weighted_median_basic() -> None:
    v = np.array([[1.0, 2.0, 3.0, np.nan]])
    assert weighted_median_rows(v, np.ones_like(v))[0] == 2.0
    assert weighted_median_rows(v, np.array([[0.0, 0.0, 1.0, 1.0]]))[0] == 3.0
    assert np.isnan(weighted_median_rows(np.array([[np.nan]]), np.ones((1, 1)))[0])


def test_strictly_before_excludes_same_day_and_future() -> None:
    k = np.array(["g"] * 3)
    h_days = np.array([10, 20, 30])
    vals = np.array([1.0, 2.0, 3.0])
    st_ = pit_group_stats(k, h_days, vals, np.array(["g", "g", "g", "h"]), np.array([10, 21, 31, 99]),
                          window=10, halflife=1e9)
    assert list(st_.count) == [0, 2, 3, 0]
    assert np.isnan(st_.median[0]) and np.isnan(st_.median[3])
    assert st_.median[2] == 2.0


def test_window_caps_to_most_recent() -> None:
    k = np.array(["g"] * 10)
    st_ = pit_group_stats(k, np.arange(10), np.arange(10.0), np.array(["g"]), np.array([100]),
                          window=3, halflife=1e9)
    assert st_.count[0] == 3 and st_.median[0] == 8.0


def test_same_day_is_leave_one_out() -> None:
    k = np.array(["g"] * 5)
    h_days = np.array([10, 20, 20, 20, 30])
    vals = np.array([1.0, 2.0, 3.0, 50.0, 4.0])
    ids = np.array([100, 101, 102, 103, 104])
    # query = history row 103 (value 50, day 20): sees days <= 20 except itself -> {1, 2, 3}
    st_ = pit_group_stats(k, h_days, vals, np.array(["g"]), np.array([20]), window=10, halflife=1e9,
                          h_ids=ids, q_ids=np.array([103]), same_day=True)
    assert st_.count[0] == 3 and st_.median[0] == 2.0
    # an unlabelled query on day 20 (id not in history) sees all four same-or-earlier rows,
    # but never the day-30 row
    st2 = pit_group_stats(k, h_days, vals, np.array(["g"]), np.array([20]), window=10, halflife=1e9,
                          h_ids=ids, q_ids=np.array([999]), same_day=True)
    assert st2.count[0] == 4 and st2.median[0] in (2.0, 3.0)
    # strictly-earlier mode ignores every day-20 row
    st3 = pit_group_stats(k, h_days, vals, np.array(["g"]), np.array([20]), window=10, halflife=1e9,
                          h_ids=ids, q_ids=np.array([103]), same_day=False)
    assert st3.count[0] == 1 and st3.median[0] == 1.0


def test_own_row_never_counts_even_in_a_full_window() -> None:
    k = np.array(["g"] * 6)
    days = np.array([1, 2, 3, 3, 3, 3])
    vals = np.array([0.0, 0.0, 9.0, 9.0, 9.0, 9.0])
    ids = np.arange(6)
    for own in range(2, 6):  # every same-day row as the query, window smaller than the day block
        st_ = pit_group_stats(k, days, vals, np.array(["g"]), np.array([3]), window=3, halflife=1e9,
                              h_ids=ids, q_ids=np.array([own]), same_day=True)
        assert st_.count[0] == 3


@settings(derandomize=True, max_examples=80, deadline=None)
@given(
    n=st.integers(1, 60), m=st.integers(1, 30), window=st.integers(1, 12),
    seed=st.integers(0, 10_000), same_day=st.booleans(), self_frac=st.floats(0.0, 1.0),
)
def test_loop_equals_vectorized(n: int, m: int, window: int, seed: int, same_day: bool, self_frac: float) -> None:
    rng = np.random.default_rng(seed)
    hk = rng.choice(["a", "b", "c"], n)
    hd = rng.integers(0, 50, n)
    hv = rng.normal(size=n)
    hv[rng.random(n) < 0.1] = np.nan
    hid = np.arange(n, dtype=np.int64)
    # some queries are history rows themselves (same key/day/id), the rest are new rows
    own = rng.random(m) < self_frac
    pick = rng.integers(0, n, m)
    qk = np.where(own, hk[pick], rng.choice(["a", "b", "d"], m))
    qd = np.where(own, hd[pick], rng.integers(0, 60, m))
    qid = np.where(own, hid[pick], -1 - np.arange(m))
    kw = {"h_ids": hid, "q_ids": qid, "same_day": same_day}
    a = pit_group_stats(hk, hd, hv, qk, qd, window, 30.0, method="vectorized", **kw)
    b = pit_group_stats(hk, hd, hv, qk, qd, window, 30.0, method="loop", **kw)
    assert np.array_equal(a.count, b.count)
    assert np.allclose(a.median, b.median, equal_nan=True)
