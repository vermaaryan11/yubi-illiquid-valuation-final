"""Point-in-time comparable statistics (leave-one-out).

For each query row (date ``t``, group ``g``, own row id ``i``) we look at labelled history rows
of the same group that are *eligible* -- dated ``<= t`` when ``same_day`` (the spec's
"information dated <= t") or strictly ``< t`` otherwise -- **excluding row i itself**, keep
the most recent ``window`` of them and compute a recency-weighted median (weight
``0.5 ** (age_days / halflife)``). A row can therefore never see its own label.

History is ordered by (group, day, canonical id) so ties within a day are resolved
independently of input row order.

Two implementations are kept: :func:`_loop_impl` (readable reference) and
:func:`_vectorized_impl` (sliding windows, production). A property test asserts they agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

FloatArr = NDArray[np.float64]
IntArr = NDArray[np.int64]


@dataclass(frozen=True)
class PitStats:
    """Per-query comparable count (capped at window) and weighted median (NaN if none)."""

    count: IntArr
    median: FloatArr


def weighted_median_rows(values: FloatArr, weights: FloatArr) -> FloatArr:
    """Row-wise weighted median; NaN values / zero weights are ignored; empty rows -> NaN."""
    w = np.where(np.isfinite(values), weights, 0.0)
    v = np.where(np.isfinite(values), values, np.inf)
    order = np.argsort(v, axis=1, kind="stable")
    vs = np.take_along_axis(v, order, axis=1)
    ws = np.take_along_axis(w, order, axis=1)
    cw = np.cumsum(ws, axis=1)
    total = cw[:, -1:]
    idx = np.argmax(cw >= 0.5 * total, axis=1)
    out = vs[np.arange(len(vs)), idx]
    out[(total[:, 0] <= 0) | ~np.isfinite(out)] = np.nan
    return out


def _vectorized_impl(h_days: IntArr, h_vals: FloatArr, q_days: IntArr, q_self: IntArr,
                     window: int, halflife: float, same_day: bool) -> PitStats:
    """One group. ``q_self`` = position of the query's own row in this history slice, or -1."""
    idx = np.asarray(np.searchsorted(h_days, q_days, side="right" if same_day else "left"), dtype=np.int64)
    has_self = (q_self >= 0) & (q_self < idx)
    w = window + 1  # one spare slot: the own row is dropped if present, else the oldest one
    pad_v = np.concatenate([np.full(w, np.nan), h_vals])
    pad_d = np.concatenate([np.zeros(w, dtype=np.int64), h_days])
    win_v = sliding_window_view(pad_v, w)[idx].copy()   # = history[idx - w : idx]
    win_d = sliding_window_view(pad_d, w)[idx]
    off = np.where(has_self, q_self - (idx - w), -1)
    drop = np.where(off >= 0, off, 0)
    win_v[np.arange(len(idx)), drop] = np.nan
    age = (q_days[:, None] - win_d).astype(np.float64)
    weights = np.where(np.isfinite(win_v), np.power(0.5, age / halflife), 0.0)
    count = np.minimum(idx - has_self.astype(np.int64), window)
    return PitStats(count=count.astype(np.int64), median=weighted_median_rows(win_v, weights))


def _loop_impl(h_days: IntArr, h_vals: FloatArr, q_days: IntArr, q_self: IntArr,
               window: int, halflife: float, same_day: bool) -> PitStats:
    """Reference: eligible = (day <= t or day < t) and not own row; keep the last ``window``."""
    count = np.zeros(len(q_days), dtype=np.int64)
    med = np.full(len(q_days), np.nan)
    pos = np.arange(len(h_days))
    for i, t in enumerate(q_days):
        ok = (h_days <= t) if same_day else (h_days < t)
        ok &= pos != q_self[i]
        sel = pos[ok][-window:]
        count[i] = len(sel)
        if len(sel):
            wts = np.power(0.5, (t - h_days[sel]) / halflife)
            med[i] = weighted_median_rows(h_vals[sel][None, :], wts[None, :])[0]
    return PitStats(count=count, median=med)


def pit_group_stats(
    h_keys: NDArray[np.str_], h_days: IntArr, h_vals: FloatArr,
    q_keys: NDArray[np.str_], q_days: IntArr,
    window: int, halflife: float, method: str = "vectorized",
    h_ids: IntArr | None = None, q_ids: IntArr | None = None, same_day: bool = False,
) -> PitStats:
    """Point-in-time grouped statistics of ``h_vals`` for each query (see module doc).

    ``h_ids`` / ``q_ids`` identify rows; a query whose id appears in the history never uses
    that history row. History is assumed pre-sorted by (day, canonical id) within a day.
    """
    impl = _vectorized_impl if method == "vectorized" else _loop_impl
    count = np.zeros(len(q_keys), dtype=np.int64)
    med = np.full(len(q_keys), np.nan)
    hid = np.arange(len(h_keys), dtype=np.int64) if h_ids is None else np.asarray(h_ids, dtype=np.int64)
    qid = np.full(len(q_keys), -1, dtype=np.int64) if q_ids is None else np.asarray(q_ids, dtype=np.int64)
    finite = np.isfinite(h_vals)
    h_keys, h_days, h_vals, hid = h_keys[finite], h_days[finite], h_vals[finite], hid[finite]
    order = np.lexsort((h_days, h_keys))  # stable: keeps the canonical within-day order
    h_keys, h_days, h_vals, hid = h_keys[order], h_days[order], h_vals[order], hid[order]
    self_pos = np.asarray(pd.Index(hid).get_indexer(qid), dtype=np.int64) if q_ids is not None \
        else np.full(len(q_keys), -1, dtype=np.int64)
    # Group queries by sorting once (O(n log n)) instead of one O(n) mask per group.
    q_order = np.argsort(q_keys, kind="stable")
    uniq, starts = np.unique(q_keys[q_order], return_index=True)
    ends = np.append(starts[1:], len(q_keys))
    h_lo = np.asarray(np.searchsorted(h_keys, uniq, side="left"), dtype=np.int64)
    h_hi = np.asarray(np.searchsorted(h_keys, uniq, side="right"), dtype=np.int64)
    for g in range(len(uniq)):
        lo, hi = int(h_lo[g]), int(h_hi[g])
        if hi == lo:
            continue
        qi = q_order[starts[g]:ends[g]]
        sp = self_pos[qi]
        local_self = np.where((sp >= lo) & (sp < hi), sp - lo, -1).astype(np.int64)
        st = impl(h_days[lo:hi], h_vals[lo:hi], q_days[qi], local_self, window, halflife, same_day)
        count[qi], med[qi] = st.count, st.median
    return PitStats(count=count, median=med)
