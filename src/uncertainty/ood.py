"""Out-of-distribution detection.

A row is OOD if any of:
* a monitored feature lies outside the training percentile band;
* its mean distance to the k nearest training rows (standardised feature space) exceeds
  the ``knn_threshold_quantile`` of leave-one-out training distances;
* it has fewer than ``features.min_comparables`` finest-level comparables;
* staleness exceeds ``uncertainty.max_staleness_days``;
* its rating is unknown, its tenor had to be clipped, or a categorical value was unseen.
OOD rows get intervals widened by ``ood_widen_factor`` and ``confidence_flag = low``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors

from src.config import AppConfig

BoolArr = NDArray[np.bool_]


@dataclass
class OODDetector:
    """Learns ranges / neighbourhood scale on training features."""

    cfg: AppConfig
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    mean: NDArray[np.float64] | None = None
    std: NDArray[np.float64] | None = None
    nn: NearestNeighbors | None = None
    threshold: float = np.inf
    vocab: dict[str, set[str]] = field(default_factory=dict)

    def _z(self, x: pd.DataFrame) -> NDArray[np.float64]:
        assert self.mean is not None and self.std is not None
        v = x[self.cfg.uncertainty.ood_features].to_numpy(np.float64)
        return (v - self.mean) / self.std

    def fit(self, train_x: pd.DataFrame) -> OODDetector:
        """Fit percentile bounds and a kNN reference set on training rows."""
        u = self.cfg.uncertainty
        lo_p, hi_p = u.feature_percentile_bounds
        self.bounds = {
            f: (float(np.percentile(train_x[f], lo_p)), float(np.percentile(train_x[f], hi_p)))
            for f in u.ood_features
        }
        v = train_x[u.ood_features].to_numpy(np.float64)
        self.mean = v.mean(axis=0)
        sd = v.std(axis=0)
        self.std = np.where(sd > 0, sd, 1.0)
        z = self._z(train_x)
        rng = np.random.default_rng(self.cfg.seed)
        if len(z) > u.knn_max_reference:
            z = z[np.sort(rng.choice(len(z), u.knn_max_reference, replace=False))]
        k = min(u.knn_k, len(z) - 1)
        self.vocab = {c: set(train_x[c].astype(str)) for c in self.cfg.data.categorical}
        if k < 1:
            self.nn, self.threshold = None, np.inf
            return self
        self.nn = NearestNeighbors(n_neighbors=k).fit(z)
        dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(z).kneighbors(z)
        self.threshold = float(np.quantile(dist[:, 1:].mean(axis=1), u.knn_threshold_quantile))
        return self

    def flags(self, x: pd.DataFrame) -> tuple[BoolArr, list[str]]:
        """Boolean OOD flag per row and a ';'-joined reason string per row."""
        u, p = self.cfg.uncertainty, self.cfg.pricing
        reasons: dict[str, BoolArr] = {}
        for f, (lo, hi) in sorted(self.bounds.items()):
            reasons[f"range:{f}"] = ((x[f] < lo) | (x[f] > hi)).to_numpy()
        if self.nn is not None and len(x):
            d, _ = self.nn.kneighbors(self._z(x))
            reasons["knn"] = d.mean(axis=1) > self.threshold
        reasons["few_comparables"] = (x["comp_count"] < self.cfg.features.min_comparables).to_numpy()
        reasons["stale"] = (x["staleness_days"] > u.max_staleness_days).to_numpy()
        reasons["unknown_rating"] = (x["rating_was_missing"] > 0).to_numpy()
        tr = x["tenor_raw"]
        reasons["tenor_clipped"] = ((tr < p.min_tenor_years) | (tr > p.max_tenor_years)).to_numpy()
        unk = self.cfg.data.unknown_token
        for c, seen in sorted(self.vocab.items()):
            vals = x[c].astype(str)
            reasons[f"unseen:{c}"] = (~vals.isin(seen) & (vals != unk)).to_numpy()
        names = list(reasons)
        mat = np.column_stack([reasons[k] for k in names]) if names else np.zeros((len(x), 0), bool)
        return mat.any(axis=1), reason_text(mat, names)


def reason_text(mat: NDArray[np.bool_], names: list[str]) -> list[str]:
    """';'-joined names of the True columns of each row.

    Each row's flag pattern is packed into one int64 bitmask, so the string is built once per
    distinct pattern (usually a handful) instead of once per row.
    """
    if mat.shape[1] == 0 or mat.shape[1] > 62:
        return [";".join(k for k, on in zip(names, row, strict=True) if on) for row in mat]
    codes = mat.astype(np.int64) @ (np.int64(1) << np.arange(mat.shape[1], dtype=np.int64))
    uniq, inverse = np.unique(codes, return_inverse=True)
    labels = [";".join(k for j, k in enumerate(names) if (int(c) >> j) & 1) for c in uniq]
    return [labels[i] for i in inverse]


def widen(point: NDArray[np.float64], lo: NDArray[np.float64], hi: NDArray[np.float64],
          factor: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Scale both half-widths around ``point`` by ``factor`` (>= 1)."""
    return point - (point - lo) * factor, point + (hi - point) * factor
