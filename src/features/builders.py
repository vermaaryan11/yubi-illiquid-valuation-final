"""Point-in-time feature construction.

Every feature for a row dated ``t`` uses only that row's own static attributes and labelled
history dated ``<= t`` (spec rule), never the row's own label:

* market level -- labelled yields on strictly earlier days (constant 0 for cross-sectional data);
* comparables -- spreads of OTHER bonds dated ``<= t`` (leave-one-out; ``< t`` if
  ``features.include_same_day`` is false), see :mod:`src.features.comparables`.

Imputation values and category vocabularies are learned on the *training* split only (``fit``).

Imputation policy: numeric NaN -> training median (or 0 if the column is entirely missing
in training), with a ``<col>_was_missing`` 0/1 flag. Unseen categories -> ``unknown`` code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.features.comparables import pit_group_stats
from src.pricing import yield_from_price

NUMERIC_FEATURES = [
    "rating_ord", "tenor_years", "coupon", "log_issue_size", "staleness_days",
    "market_level", "comp_count", "comp_spread_fine", "comp_spread", "comp_level",
    "coupon_was_missing", "issue_size_was_missing", "staleness_was_missing", "rating_was_missing",
]
_IMPUTED = {
    "coupon": "coupon_was_missing",
    "log_issue_size": "issue_size_was_missing",
    "staleness_days": "staleness_was_missing",
    "rating_ord": "rating_was_missing",
}


def _days(s: pd.Series) -> np.ndarray:
    """Datetime -> integer days since epoch (NaT -> min int, only used on valid rows)."""
    return (s.to_numpy(dtype="datetime64[D]").astype("int64")).astype(np.int64)


def rating_bucket(rating: pd.Series, unknown: str) -> pd.Series:
    """Letter grade without +/- modifier (``AA+`` -> ``AA``); unknown stays unknown."""
    return rating.str.replace(r"[+-]$", "", regex=True).where(rating != unknown, unknown)


def tenor_bucket(tenor: pd.Series, edges: list[float]) -> pd.Series:
    """Index of the configured tenor bucket as a string label (``t0``, ``t1``, ...)."""
    b = np.digitize(tenor.fillna(0.0).to_numpy(), edges[1:-1], right=False)
    return pd.Series([f"t{i}" for i in b], index=tenor.index)


def concat_keys(df: pd.DataFrame, cols: list[str], sep: str = "|") -> np.ndarray:
    """Row-wise ``sep.join`` of ``cols`` as strings, built column-wise (vectorised).

    Equivalent to ``df[cols].astype(str).agg(sep.join, axis=1)`` but avoids a Python call per
    row, and returns an empty 1-D array for an empty frame (``agg`` returns a 2-D frame there).
    """
    if not cols:
        return np.full(len(df), "*", dtype=object).astype(str)
    out = df[cols[0]].astype(str)
    for c in cols[1:]:
        out = out + sep + df[c].astype(str)
    return out.to_numpy(dtype=str)


def _group_keys(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return concat_keys(df, cols)


def is_cross_sectional(static: pd.DataFrame, cfg: AppConfig) -> bool:
    """True when labelled rows span fewer than ``split.min_distinct_dates`` dates (no time axis)."""
    lab = static[static["label_valid"]] if "label_valid" in static else static
    return int(lab["day"].nunique()) < cfg.split.min_distinct_dates


@dataclass
class History:
    """Labelled history in model space, used for point-in-time comparables."""

    frame: pd.DataFrame  # base columns + tenor_years, yield, market_level, spread


@dataclass
class FeatureBuilder:
    """Learns imputation values/vocabularies on train, then builds features for any rows."""

    cfg: AppConfig
    impute: dict[str, float] = field(default_factory=dict)
    vocab: dict[str, list[str]] = field(default_factory=dict)
    cross_sectional: bool = False  # too few distinct dates: no time drift to remove

    # ----- static attributes -------------------------------------------------------------
    def static(self, df: pd.DataFrame) -> pd.DataFrame:
        """Row-local attributes (no history): tenor, raw numerics, buckets, validity."""
        p, d = self.cfg.pricing, self.cfg.data
        out = df.copy()
        tenor = (out["maturity"] - out["as_of"]).dt.days / 365.25
        out["tenor_raw"] = tenor
        out["tenor_years"] = tenor.clip(p.min_tenor_years, p.max_tenor_years)
        out["priceable"] = out["row_valid"] & tenor.notna()
        # schema.validate_frame guarantees these optional columns exist (possibly all-missing)
        out["log_issue_size"] = np.log1p(out[d.issue_size_col])
        out["staleness_days"] = out[d.staleness_col]
        out["rating_bucket"] = rating_bucket(out["rating"], d.unknown_token)
        out["tenor_bucket"] = tenor_bucket(out["tenor_years"], self.cfg.features.tenor_bucket_edges)
        out["day"] = np.where(out["as_of"].notna(), _days(out["as_of"].fillna(pd.Timestamp(0))), 0)
        return out

    def fit(self, train_static: pd.DataFrame) -> FeatureBuilder:
        """Learn imputation medians and categorical vocabularies from training rows only."""
        self.impute = {}
        for col in sorted(_IMPUTED):
            med = float(np.nanmedian(train_static[col])) if train_static[col].notna().any() else 0.0
            self.impute[col] = med
        unk = self.cfg.data.unknown_token
        self.vocab = {
            c: [unk, *sorted(set(train_static[c].astype(str)) - {unk})]
            for c in self.cfg.data.categorical
        }
        self.cross_sectional = is_cross_sectional(train_static, self.cfg)
        return self

    def _market_level(self, h: pd.DataFrame, q_days: np.ndarray) -> np.ndarray:
        """Market level from labelled yields on STRICTLY earlier days (never the same day).

        Keeping same-day yields out of the level is what stops a second-order leak: if bond j's
        spread were measured against a level containing bond i's yield, i's own label would
        reach i's comparables through j. In cross-sectional data (no earlier days) the level is
        a constant 0, so spreads are plain yields.
        """
        f = self.cfg.features
        if self.cross_sectional:
            return np.zeros(len(q_days))
        all_h, all_q = np.full(len(h), "*"), np.full(len(q_days), "*")
        return pit_group_stats(all_h, h["day"].to_numpy(np.int64), h["yield"].to_numpy(), all_q, q_days,
                               f.market_window, f.recency_halflife_days,
                               same_day=False).median  # market level: strictly earlier days only

    def impute_frame(self, s: pd.DataFrame) -> pd.DataFrame:
        """Apply training-fitted imputation and add ``_was_missing`` flags."""
        out = s.copy()
        for col, flag in sorted(_IMPUTED.items()):
            miss = out[col].isna()
            out[flag] = miss.astype(np.float64)
            out[col] = out[col].fillna(self.impute[col]).astype(np.float64)
        for c, vocab in sorted(self.vocab.items()):
            pos = pd.Series(np.arange(len(vocab), dtype=np.float64), index=vocab)
            out[f"{c}_code"] = out[c].map(pos).fillna(0.0).astype(np.float64)
        return out

    # ----- history ----------------------------------------------------------------------
    def build_history(self, labelled_static: pd.DataFrame) -> History:
        """Compute yields, point-in-time market level and spreads for labelled rows."""
        h = self.impute_frame(labelled_static[labelled_static["priceable"]])
        h = h.sort_values(["day", "bond_id", "_row"], kind="mergesort").reset_index(drop=True)
        h["yield"] = yield_from_price(h["price"], h["coupon"], h["tenor_years"], self.cfg.pricing)
        h["market_level"] = self._market_level(h, h["day"].to_numpy(np.int64))
        h["spread"] = h["yield"] - h["market_level"]
        return History(frame=h)

    # ----- features ---------------------------------------------------------------------
    def transform(self, static_rows: pd.DataFrame, history: History) -> pd.DataFrame:
        """Full point-in-time feature frame for ``static_rows`` given labelled ``history``."""
        f = self.cfg.features
        x = self.impute_frame(static_rows)
        h = history.frame
        q_days = x["day"].to_numpy(np.int64)
        h_days = h["day"].to_numpy(np.int64)
        h_ids, q_ids = h["_row"].to_numpy(np.int64), x["_row"].to_numpy(np.int64)
        x["market_level"] = self._market_level(h, q_days)
        level_used = np.full(len(x), np.nan)
        spread_used = np.full(len(x), np.nan)
        for li, cols in enumerate(f.comparable_levels):
            # Comparables: labels dated <= t of OTHER bonds (leave-one-out), or < t if configured.
            st = pit_group_stats(_group_keys(h, cols), h_days, h["spread"].to_numpy(),
                                 _group_keys(x, cols), q_days, f.max_comparables,
                                 f.recency_halflife_days, h_ids=h_ids, q_ids=q_ids,
                                 same_day=f.include_same_day)
            if li == 0:
                x["comp_count"] = st.count.astype(np.float64)
                x["comp_spread_fine"] = st.median
            ok = np.isnan(level_used) & (st.count >= f.min_comparables) & np.isfinite(st.median)
            if li == len(f.comparable_levels) - 1:  # global level: accept any evidence
                ok = np.isnan(level_used) & (st.count >= 1) & np.isfinite(st.median)
            level_used[ok], spread_used[ok] = li, st.median[ok]
        x["comp_level"] = level_used
        x["comp_spread"] = spread_used
        x["has_history"] = np.isfinite(x["market_level"]) & np.isfinite(x["comp_spread"])
        return x

    def categorical_columns(self) -> list[str]:
        """Names of the encoded categorical feature columns."""
        return [f"{c}_code" for c in self.cfg.data.categorical]

    def feature_columns(self) -> list[str]:
        """Ordered model feature names."""
        return NUMERIC_FEATURES + self.categorical_columns()
