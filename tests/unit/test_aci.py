"""Adaptive Conformal Inference: update rule, walk-forward strictness, order independence."""

from __future__ import annotations

import numpy as np

from src.conformal.aci import aci_path
from src.conformal.mondrian import MondrianCalibrator
from tests.conftest import fast_cfg

CFG = fast_cfg()


def _cal(n: int = 400, seed: int = 0, alpha: float = 0.1) -> MondrianCalibrator:
    rng = np.random.default_rng(seed)
    keys = [np.array(["s"] * n)] * 2 + [np.array(["*"] * n)]
    return MondrianCalibrator(CFG.conformal, alpha).fit(rng.normal(size=n), keys)


def _keys(n: int) -> list[np.ndarray]:
    return [np.array(["s"] * n)] * 2 + [np.array(["*"] * n)]


def test_per_row_alpha_lookup_is_monotone() -> None:
    cal = _cal()
    alphas = np.array([0.5, 0.2, 0.1, 0.05, 0.01])
    q = cal.lookup(_keys(5), alpha=alphas).qhat
    assert (np.diff(q) >= 0).all()                     # smaller alpha => larger margin
    assert q[2] == cal.lookup(_keys(1)).qhat[0]        # default alpha == nominal


def test_gamma_zero_is_plain_conformal() -> None:
    path = aci_path(_cal(), np.arange(50), np.full(50, 99.0), _keys(50), gamma=0.0)
    assert np.allclose(path.at(np.arange(60)), 0.1)


def test_misses_lower_alpha_and_hits_raise_it() -> None:
    cal = _cal()
    days = np.repeat(np.arange(20), 3)
    miss = aci_path(cal, days, np.full(60, 99.0), _keys(60), gamma=0.05)
    hit = aci_path(cal, days, np.full(60, -99.0), _keys(60), gamma=0.05)
    assert (np.diff(miss.alphas) < 0).all() and miss.final < 0.1
    assert (np.diff(hit.alphas) > 0).all() and hit.final > 0.1
    # one update per DATE: 20 dates of all-miss => alpha = 0.1 + 20 * 0.05 * (0.1 - 1)
    assert np.isclose(miss.final, 0.1 + 20 * 0.05 * (0.1 - 1.0))


def test_walk_forward_uses_strictly_earlier_dates() -> None:
    path = aci_path(_cal(), np.array([10, 20]), np.array([99.0, 99.0]), _keys(2), gamma=0.05)
    a = path.at(np.array([5, 10, 11, 20, 21]))
    assert a[0] == a[1] == 0.1            # nothing before day 10 (same day excluded)
    assert a[2] == a[3] < 0.1             # day-10 feedback only
    assert a[4] < a[3]                    # both feedback dates


def test_path_independent_of_row_order() -> None:
    rng = np.random.default_rng(1)
    days = rng.integers(0, 30, 200)
    scores = rng.normal(size=200) * 1.5
    p1 = aci_path(_cal(), days, scores, _keys(200), gamma=0.02)
    perm = rng.permutation(200)
    p2 = aci_path(_cal(), days[perm], scores[perm], _keys(200), gamma=0.02)
    assert np.array_equal(p1.days, p2.days) and np.allclose(p1.alphas, p2.alphas)
