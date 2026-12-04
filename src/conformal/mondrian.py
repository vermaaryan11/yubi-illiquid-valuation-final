"""Mondrian (segment-aware) conformal calibration.

Sorted calibration scores are stored per segment at each level of
``conformal.segment_levels`` (finest first, ending with the global level). For a query with
miscoverage ``alpha`` (the nominal one, or a per-row value from ACI), the margin is the k-th
smallest score of the finest segment that holds at least ``conformal.min_segment_n`` scores
*and* has k <= n, with k = ceil((n+1)(1-alpha)); otherwise the parent segment is used, finally
the global one. If even the global set has k > n, the margin is ``max(score) *
infinite_qhat_inflation`` and the row is flagged low-confidence.
``conformal.shift_inflation`` multiplies every margin (protection against time shift).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from src.config import ConformalConfig
from src.conformal.cqr import inflate

FloatArr = NDArray[np.float64]
StrArr = NDArray[np.str_]
IntArr = NDArray[np.int64]


@dataclass(frozen=True)
class MondrianLookup:
    """Per-row margin, the hierarchy depth used (0 = finest) and the k>n flag."""

    qhat: FloatArr
    depth: IntArr
    infinite: NDArray[np.bool_]


def conformal_k_array(n: int, alpha: FloatArr) -> IntArr:
    """Vectorised k = ceil((n+1)(1-alpha)); rounding guards against float noise."""
    return np.ceil(np.round((n + 1) * (1.0 - alpha), 9)).astype(np.int64)


def group_rows(keys: StrArr) -> list[tuple[str, IntArr]]:
    """(key, row indices) for each distinct key, keys in sorted order (one sort, no masks)."""
    if len(keys) == 0:
        return []
    order = np.argsort(keys, kind="stable")
    uniq, starts = np.unique(keys[order], return_index=True)
    ends = np.append(starts[1:], len(keys))
    return [(str(k), order[a:b]) for k, a, b in zip(uniq, starts, ends, strict=True)]


@dataclass
class MondrianCalibrator:
    """Sorted calibration scores per segment, for one nominal miscoverage ``alpha``."""

    cfg: ConformalConfig
    alpha: float
    segments: list[dict[str, FloatArr]] = field(default_factory=list)

    def fit(self, scores: FloatArr, keys_by_level: list[StrArr]) -> MondrianCalibrator:
        """Store sorted finite scores of every large-enough segment at every level."""
        finite = np.isfinite(scores)
        last = len(keys_by_level) - 1
        self.segments = []
        for li, keys in enumerate(keys_by_level):
            fs, fk = scores[finite], keys[finite]
            table: dict[str, FloatArr] = {}
            for key, rows in group_rows(fk):
                if len(rows) >= self.cfg.min_segment_n or li == last:
                    table[key] = np.sort(fs[rows])
            self.segments.append(table)
        return self

    def lookup(self, keys_by_level: list[StrArr], alpha: FloatArr | None = None) -> MondrianLookup:
        """Margins for query rows; ``alpha`` overrides the nominal miscoverage per row.

        Rows get NaN when no calibration data exists at all (the caller falls back).
        """
        n = len(keys_by_level[0])
        last = len(keys_by_level) - 1
        a = np.full(n, self.alpha) if alpha is None else np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)
        q = np.full(n, np.nan)
        depth = np.full(n, last, dtype=np.int64)
        infinite = np.zeros(n, dtype=bool)
        for li, keys in enumerate(keys_by_level):
            table = self.segments[li] if li < len(self.segments) else {}
            pending = np.flatnonzero(np.isnan(q))
            if not len(pending) or not table:
                continue
            for key, sub in group_rows(keys[pending]):
                s = table.get(key)
                if s is None:
                    continue
                rows = pending[sub]
                k = conformal_k_array(len(s), a[rows])
                ok = k <= len(s)
                q[rows[ok]] = s[np.maximum(k[ok], 1) - 1]
                depth[rows[ok]] = li
                if li == last and (~ok).any():  # k > n even globally: cap and flag
                    q[rows[~ok]] = float(inflate(s[-1], self.cfg.infinite_qhat_inflation))
                    depth[rows[~ok]] = li
                    infinite[rows[~ok]] = True
        valid = np.isfinite(q)
        q[valid] = inflate(q[valid], self.cfg.shift_inflation)
        return MondrianLookup(qhat=q, depth=depth, infinite=infinite)
