"""Conformalized Quantile Regression (Romano et al., 2019), written out by hand.

For nominal level ``1 - alpha`` with raw quantile predictions ``lo(x), hi(x)``:

    score_i = max(lo(x_i) - y_i, y_i - hi(x_i)) / s_i          (s_i = 1 unless normalised)
    k       = ceil((n + 1) * (1 - alpha))
    qhat    = k-th smallest score                               (k > n  =>  qhat = +inf)
    C(x)    = [lo(x) - qhat * s(x), hi(x) + qhat * s(x)]

Under exchangeability of calibration and test points, P(y in C(x)) >= 1 - alpha.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

FloatArr = NDArray[np.float64]


def cqr_scores(lo: FloatArr, hi: FloatArr, y: FloatArr, scale: FloatArr | None = None) -> FloatArr:
    """Signed conformity scores; negative when y lies strictly inside [lo, hi]."""
    s = np.maximum(lo - y, y - hi)
    return s if scale is None else s / scale


def conformal_k(n: int, alpha: float) -> int:
    """Order-statistic index k = ceil((n+1)(1-alpha)) (1-based); may exceed n."""
    # round() guards against float noise such as (n+1)*0.9 = 90.00000000000001
    return math.ceil(round((n + 1) * (1.0 - alpha), 9))


def conformal_qhat(scores: FloatArr, alpha: float) -> float:
    """k-th smallest finite score, or +inf when k > n (too few calibration points)."""
    s = np.sort(scores[np.isfinite(scores)])
    k = conformal_k(len(s), alpha)
    if k > len(s) or len(s) == 0:
        return math.inf
    return float(s[k - 1])


def inflate(qhat: FloatArr | float, factor: float) -> FloatArr:
    """Widen additive margins by ``factor`` >= 1 regardless of their sign (vectorised)."""
    q = np.asarray(qhat, dtype=np.float64)
    return np.where(q >= 0, q * factor, q / factor)


def cqr_interval(
    lo: FloatArr, hi: FloatArr, qhat: FloatArr, scale: FloatArr | None = None
) -> tuple[FloatArr, FloatArr]:
    """Apply per-row margins ``qhat`` (optionally scaled) to raw quantile bounds."""
    m = qhat if scale is None else qhat * scale
    return lo - m, hi + m
