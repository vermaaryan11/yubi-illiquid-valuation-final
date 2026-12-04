"""Strictly time-based splitting. Random splits are never used anywhere.

(The single exception is data with no time axis -- fewer than ``split.min_distinct_dates``
labelled dates -- where :func:`cross_sectional_split` assigns whole bonds by a deterministic
hash; there is no temporal order in such data to leak along.)

Boundaries are placed on *dates*, so all rows sharing a date fall in the same split, and
``train.max < calib.min`` and ``calib.max < test.min`` hold strictly (asserted).

Bond re-appearance (``split.bond_policy``):
* ``drop_later`` (default): a bond observed in an earlier split is removed from later
  splits, so a model is never evaluated on a bond whose own price it trained on.
* ``allow``: keep it (valid when only past observations are used, as features are point-in-time).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import SplitConfig

IntArr = NDArray[np.int64]


class SplitError(ValueError):
    """Raised when the data cannot support the requested split."""


@dataclass(frozen=True)
class TimeSplit:
    """Positional indices into the labelled frame for each split."""

    train: IntArr
    calib: IntArr
    test: IntArr


def _boundary(sorted_dates: NDArray[np.datetime64], frac: float) -> np.datetime64:
    pos = int(np.clip(np.ceil(len(sorted_dates) * frac), 1, len(sorted_dates) - 1))
    return sorted_dates[pos]


def _drop_seen(idx: IntArr, ids: NDArray[np.str_], seen: set[str]) -> IntArr:
    keep = np.array([ids[i] not in seen for i in idx], dtype=bool)
    return idx[keep] if len(idx) else idx


def time_split(
    dates: pd.Series, bond_ids: pd.Series, cfg: SplitConfig, with_test: bool = True
) -> TimeSplit:
    """Split labelled rows into train | calib | test by date (oldest -> newest).

    With ``with_test=False`` (predict mode) the test share is given to nothing: train and
    calib keep their relative proportions and cover all labelled rows.
    """
    d = dates.to_numpy(dtype="datetime64[ns]")
    ids = bond_ids.to_numpy(dtype=str)
    if len(d) < 3:
        raise SplitError(f"need at least 3 labelled rows to split, got {len(d)}")
    order = np.sort(d)
    if with_test:
        b1 = _boundary(order, cfg.train_frac)
        b2 = _boundary(order, cfg.train_frac + cfg.calib_frac)
    else:
        b1 = _boundary(order, cfg.train_frac / (cfg.train_frac + cfg.calib_frac))
        b2 = order[-1] + np.timedelta64(1, "ns")
    pos = np.arange(len(d), dtype=np.int64)
    train, calib, test = pos[d < b1], pos[(d >= b1) & (d < b2)], pos[d >= b2]
    if cfg.bond_policy == "drop_later":
        seen = set(ids[train].tolist())
        calib = _drop_seen(calib, ids, seen)
        seen |= set(ids[calib].tolist())
        test = _drop_seen(test, ids, seen)
    if len(train) == 0 or len(calib) == 0 or (with_test and len(test) == 0):
        raise SplitError("time split produced an empty partition (too few distinct dates)")
    assert_time_ordered(d, train, calib, test)
    return TimeSplit(train=train, calib=calib, test=test)


def assert_time_ordered(d: NDArray[np.datetime64], *parts: IntArr) -> None:
    """Raise if any non-empty split is not strictly later than the previous one."""
    prev_max: np.datetime64 | None = None
    for part in parts:
        if len(part) == 0:
            continue
        lo, hi = d[part].min(), d[part].max()
        if prev_max is not None and not prev_max < lo:
            raise SplitError(f"time leakage: split starting {lo} overlaps previous ending {prev_max}")
        prev_max = hi


def _bond_unit_hash(ids: NDArray[np.str_]) -> NDArray[np.float64]:
    """Deterministic, platform-independent value in [0, 1) per bond id (BLAKE2b; no RNG)."""
    cache = {s: int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big") / 2.0**64
             for s in set(ids.tolist())}
    return np.array([cache[s] for s in ids], dtype=np.float64)


def cross_sectional_split(bond_ids: pd.Series, cfg: SplitConfig, with_test: bool = True) -> TimeSplit:
    """Split data that has no time axis (fewer than ``split.min_distinct_dates`` dates).

    Within one valuation date there is no ordering to leak along, so whole bonds are assigned
    to train | calib | test by a hash of ``bond_id``. The assignment is deterministic,
    independent of row order, and keeps every row of a bond in one split. It is used only
    when a time split is impossible; otherwise splits are always time-based.
    """
    ids = bond_ids.to_numpy(dtype=str)
    if len(ids) < 3:
        raise SplitError(f"need at least 3 labelled rows to split, got {len(ids)}")
    u = _bond_unit_hash(ids)
    if with_test:
        b1, b2 = cfg.train_frac, cfg.train_frac + cfg.calib_frac
    else:
        b1, b2 = cfg.train_frac / (cfg.train_frac + cfg.calib_frac), 1.0 + 1e-12
    pos = np.arange(len(ids), dtype=np.int64)
    train, calib, test = pos[u < b1], pos[(u >= b1) & (u < b2)], pos[u >= b2]
    if len(train) == 0 or len(calib) == 0 or (with_test and len(test) == 0):
        raise SplitError("cross-sectional split produced an empty partition (too few bonds)")
    return TimeSplit(train=train, calib=calib, test=test)


def rolling_origin_folds(dates: pd.Series, n_folds: int) -> list[tuple[IntArr, IntArr]]:
    """Expanding-window folds for small data: fold k trains on chunks[:k+1], validates chunk k+1.

    Chunks are contiguous blocks of distinct dates, so every fold is time-ordered.
    """
    d = dates.to_numpy(dtype="datetime64[ns]")
    uniq = np.unique(d)
    n_chunks = min(n_folds + 1, len(uniq))
    if n_chunks < 2:
        return []
    edges = [uniq[int(round(i * len(uniq) / n_chunks))] for i in range(1, n_chunks)]
    chunk = np.searchsorted(np.asarray(edges), d, side="right")
    pos = np.arange(len(d), dtype=np.int64)
    folds = []
    for k in range(n_chunks - 1):
        tr, va = pos[chunk <= k], pos[chunk == k + 1]
        if len(tr) and len(va):
            assert_time_ordered(d, tr, va)
            folds.append((tr, va))
    return folds
