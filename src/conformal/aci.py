"""Adaptive Conformal Inference (Gibbs & Candes, 2021) on top of Mondrian CQR.

Split conformal is only guaranteed under exchangeability; a regime shift after calibration
(wider spreads, noisier quotes) silently breaks it. ACI tracks a *working* miscoverage
``alpha_d`` from realised misses and feeds it to the Mondrian quantile lookup:

    alpha_{d+1} = alpha_d + gamma * (alpha - err_d)

where ``err_d`` is the fraction of feedback rows dated ``d`` whose conformity score exceeded
the margin in force (one update per *date*, so the dynamics do not depend on how many bonds
trade per day). Because ``err_d`` lies in [0, 1], Gibbs & Candes' bound applies to the
date-averaged miscoverage: |mean(err) - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma * D).

Feedback is walk-forward: a query dated ``t`` uses ``alpha`` after the last feedback date
strictly before ``t`` (never its own or a same-day label). ``gamma = 0`` disables ACI and
recovers plain Mondrian CQR exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.conformal.mondrian import MondrianCalibrator

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]
StrArr = NDArray[np.str_]


@dataclass(frozen=True)
class AlphaPath:
    """Step function: ``alphas[i]`` is in force after feedback date ``days[i]``."""

    days: IntArr
    alphas: FloatArr
    alpha0: float

    def at(self, query_days: IntArr) -> FloatArr:
        """Working alpha for queries dated ``query_days`` (uses dates strictly before)."""
        i = np.searchsorted(self.days, np.asarray(query_days, dtype=np.int64), side="left")
        if len(self.days) == 0:
            return np.full(len(i), self.alpha0)
        return np.where(i == 0, self.alpha0, self.alphas[np.maximum(i - 1, 0)])

    @property
    def final(self) -> float:
        """Working alpha after the last feedback date."""
        return float(self.alphas[-1]) if len(self.alphas) else self.alpha0


def aci_path(
    cal: MondrianCalibrator, days: IntArr, scores: FloatArr, keys_by_level: list[StrArr], gamma: float
) -> AlphaPath:
    """Run ACI over feedback rows (``days``, normalised conformity ``scores``, segment keys)."""
    alpha0 = cal.alpha
    ok = np.isfinite(scores)
    if gamma <= 0 or not ok.any():
        return AlphaPath(np.array([], dtype=np.int64), np.array([], dtype=np.float64), alpha0)
    d = np.asarray(days, dtype=np.int64)[ok]
    s = scores[ok]
    keys = [k[ok] for k in keys_by_level]
    order = np.argsort(d, kind="stable")
    uniq, starts = np.unique(d[order], return_index=True)
    ends = np.append(starts[1:], len(d))
    alphas = np.empty(len(uniq))
    a = alpha0
    for g in range(len(uniq)):
        rows = order[starts[g]:ends[g]]
        lk = cal.lookup([k[rows] for k in keys], alpha=np.full(len(rows), a))
        covered = np.isfinite(lk.qhat)
        if covered.any():
            err = float(np.mean(s[rows][covered] > lk.qhat[covered]))
            a = a + gamma * (alpha0 - err)
        alphas[g] = a
    return AlphaPath(uniq.astype(np.int64), alphas, alpha0)
