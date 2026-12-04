"""Gradient-boosted quantile regression (one HistGradientBoostingRegressor per quantile).

* Fixed, small hyper-parameters from config; ``random_state`` from config; early stopping
  off (it would draw a random validation split).
* Optional monotonic constraint on ``rating_ord``: worse rating => higher spread/yield
  (or lower log-price), holding the other features fixed.
* Non-crossing enforced by sorting the predicted quantiles per row.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import AppConfig
from src.model.target import is_decreasing

FloatArr = NDArray[np.float64]


@dataclass
class QuantileModel:
    """A set of per-quantile boosted models with a shared feature list."""

    cfg: AppConfig
    features: list[str]
    categorical: list[str]
    models: dict[float, HistGradientBoostingRegressor] = field(default_factory=dict)
    rating_grid: FloatArr = field(default_factory=lambda: np.array([], dtype=np.float64))

    def _monotone(self) -> list[int]:
        sign = 1 if is_decreasing(self.cfg) else -1
        use = self.cfg.model.monotonic_rating
        return [sign if (use and f == "rating_ord") else 0 for f in self.features]

    def fit(self, x: pd.DataFrame, y: FloatArr) -> QuantileModel:
        """Fit one model per configured quantile on finite targets."""
        m = self.cfg.model
        ok = np.isfinite(y)
        xv = x.loc[ok, self.features].to_numpy(np.float64)
        if "rating_ord" in self.features:
            self.rating_grid = np.unique(xv[:, self.features.index("rating_ord")])
        cats = np.array([f in self.categorical for f in self.features], dtype=bool)
        self.models = {}
        for q in m.quantiles:
            est = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=m.max_iter,
                learning_rate=m.learning_rate, max_leaf_nodes=m.max_leaf_nodes,
                min_samples_leaf=m.min_samples_leaf, l2_regularization=m.l2_regularization,
                categorical_features=cats if cats.any() else None,
                monotonic_cst=self._monotone(), early_stopping=False,
                random_state=self.cfg.seed,
            )
            self.models[q] = est.fit(xv, y[ok])
        return self

    def _raw(self, xv: FloatArr) -> FloatArr:
        return np.column_stack([self.models[q].predict(xv) for q in sorted(self.models)])

    def _rating_projection(self, xv: FloatArr, raw: FloatArr) -> FloatArr:
        """Project predictions onto functions monotone in ``rating_ord`` (by construction).

        sklearn's quantile loss re-fits leaf values after each tree, which can break
        ``monotonic_cst``. We therefore evaluate every row at each training rating grade g and
        replace f(g) by the average of its running max from below and running min from above
        (both monotone; equal to f when f is already monotone), then read it off at the row's
        own grade (clipped into its neighbouring grades when between grid points).
        """
        j = self.features.index("rating_ord")
        grid = self.rating_grid
        sign = 1.0 if is_decreasing(self.cfg) else -1.0
        stacked = np.repeat(xv[None, :, :], len(grid), axis=0)
        stacked[:, :, j] = grid[:, None]
        f = sign * self._raw(stacked.reshape(-1, xv.shape[1])).reshape(len(grid), len(xv), -1)
        proj = 0.5 * (np.maximum.accumulate(f, axis=0) + np.minimum.accumulate(f[::-1], axis=0)[::-1])
        r = np.clip(xv[:, j], grid[0], grid[-1])
        lo_i = np.clip(np.searchsorted(grid, r, side="right") - 1, 0, len(grid) - 1)
        hi_i = np.clip(np.searchsorted(grid, r, side="left"), 0, len(grid) - 1)
        rows = np.arange(len(xv))
        out = np.clip(sign * raw, proj[lo_i, rows, :], proj[hi_i, rows, :])
        return sign * out

    def predict(self, x: pd.DataFrame) -> FloatArr:
        """Return an (n, n_quantiles) array of sorted (non-crossing) quantile predictions."""
        xv = x[self.features].to_numpy(np.float64)
        preds = self._raw(xv)
        if self.cfg.model.monotonic_rating and len(self.rating_grid) > 1 and len(xv):
            preds = self._rating_projection(xv, preds)
        return np.sort(preds, axis=1)

    @property
    def quantiles(self) -> list[float]:
        """Fitted quantile levels in ascending order."""
        return sorted(self.models)
