"""CQR order-statistic math, including the k > n case, and Mondrian fallback."""

from __future__ import annotations

import math

import numpy as np

from src.conformal.cqr import conformal_k, conformal_qhat, cqr_interval, cqr_scores, inflate
from src.conformal.mondrian import MondrianCalibrator
from tests.conftest import fast_cfg


def test_k_index_math() -> None:
    assert conformal_k(9, 0.1) == 9      # ceil(10 * 0.9) = 9
    assert conformal_k(99, 0.1) == 90    # float-noise guard: (100)*0.9 must not become 91
    assert conformal_k(19, 0.05) == 19
    assert conformal_k(8, 0.1) == 9      # k > n


def test_qhat_is_kth_smallest() -> None:
    scores = np.arange(1.0, 20.0)[::-1]  # 19 scores, unsorted
    assert conformal_qhat(scores, 0.1) == 18.0  # k = ceil(20*0.9) = 18


def test_qhat_infinite_when_k_exceeds_n() -> None:
    assert math.isinf(conformal_qhat(np.array([0.1, 0.2, 0.3]), 0.05))
    assert math.isinf(conformal_qhat(np.array([]), 0.5))


def test_scores_and_interval() -> None:
    lo, hi, y = np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), np.array([0.5, 2.0, -1.0])
    s = cqr_scores(lo, hi, y)
    assert np.allclose(s, [-0.5, 1.0, 1.0])
    a, b = cqr_interval(lo, hi, np.array([0.25] * 3))
    assert np.allclose(a, -0.25) and np.allclose(b, 1.25)


def test_inflate_widens_for_both_signs() -> None:
    assert inflate(1.0, 1.5) == 1.5
    assert inflate(-1.0, 2.0) == -0.5


def test_mondrian_falls_back_to_parent_then_global() -> None:
    cfg = fast_cfg(**{"conformal.min_segment_n": 30})
    rng = np.random.default_rng(0)
    n = 200
    fine = np.array(["A|t1"] * 150 + ["B|t1"] * 50)
    coarse = np.array(["A"] * 150 + ["B"] * 50)
    glob = np.array(["*"] * n)
    scores = np.concatenate([rng.normal(0, 1, 150), rng.normal(5, 1, 50)])
    cal = MondrianCalibrator(cfg.conformal, 0.1).fit(scores, [fine, coarse, glob])
    q = cal.lookup([np.array(["A|t1", "B|t1", "C|t9"]), np.array(["A", "B", "C"]), np.array(["*"] * 3)])
    assert list(q.depth) == [0, 0, 2]   # C unseen -> global
    assert q.qhat[1] > q.qhat[0]        # segment B is noisier -> larger margin
    cal_small = MondrianCalibrator(fast_cfg(**{"conformal.min_segment_n": 100}).conformal, 0.1).fit(
        scores, [fine, coarse, glob])
    q2 = cal_small.lookup([np.array(["B|t1"]), np.array(["B"]), np.array(["*"])])
    assert q2.depth[0] == 2             # 50 < 100 -> parent also too small -> global


def test_mondrian_infinite_global_flags_and_inflates() -> None:
    cfg = fast_cfg()
    keys = [np.array(["x"] * 3), np.array(["x"] * 3), np.array(["*"] * 3)]
    cal = MondrianCalibrator(cfg.conformal, 0.05).fit(np.array([0.1, 0.2, 0.3]), keys)
    q = cal.lookup(keys)
    assert q.infinite.all()
    assert np.allclose(q.qhat, 0.3 * cfg.conformal.infinite_qhat_inflation)
