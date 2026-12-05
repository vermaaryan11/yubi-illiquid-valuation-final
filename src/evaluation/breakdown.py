"""Held-out breakdowns written to ``metrics.json`` (all deterministic; bootstrap seeded by ``seed``).

* :func:`yield_errors_bp` - point error in yield basis points (duration-free) and in price.
* :func:`coverage_by_staleness`, :func:`coverage_by_period` - coverage, width and MAE per bucket.
* :func:`bootstrap_report` - percentile CIs for MAE, MAE(model - baseline) and coverage.
* :func:`pit_bins` - PIT histogram on the predicted quantile grid (observed vs expected mass).
* :func:`last_trade_report` - rows whose bond traded earlier: naive last price vs model vs final.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig, level_label
from src.evaluation.metrics import coverage, quantile_grid
from src.pricing import yield_from_price

FloatArr = NDArray[np.float64]


def yield_errors_bp(y: FloatArr, df: pd.DataFrame, cfg: AppConfig, col: str = "point") -> dict[str, float]:
    """MAE / RMSE / median absolute error of ``col`` in yield bp (via each bond's coupon and tenor)."""
    pt = df[col].to_numpy(np.float64)
    c, t = df["coupon"].to_numpy(np.float64), df["tenor_years"].to_numpy(np.float64)
    ok = np.isfinite(pt) & np.isfinite(y) & np.isfinite(c) & np.isfinite(t)
    if not ok.any():
        return {"n": 0}
    e = (yield_from_price(pt[ok], c[ok], t[ok], cfg.pricing) - yield_from_price(y[ok], c[ok], t[ok], cfg.pricing)) * 1e4
    pe = pt[ok] - y[ok]
    return {"n": int(ok.sum()), "mae_bp": float(np.mean(np.abs(e))), "rmse_bp": float(np.sqrt(np.mean(e ** 2))),
            "median_abs_bp": float(np.median(np.abs(e))), "rmse_price": float(np.sqrt(np.mean(pe ** 2)))}


def _group_report(y: FloatArr, df: pd.DataFrame, keys: NDArray[np.str_], cfg: AppConfig) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in sorted(set(keys.tolist())):
        m = keys == key
        g = df[m]
        rec: dict[str, float] = {"n": float(m.sum())}
        for lv in cfg.conformal.levels:
            lab = level_label(lv)
            rec[f"cov_{lab}"] = coverage(y[m], g[f"lo_{lab}"].to_numpy(np.float64), g[f"hi_{lab}"].to_numpy(np.float64))
        rec["mean_width_bp"] = float(np.nanmean(g["width_bp"])) if np.isfinite(g["width_bp"]).any() else float("nan")
        rec["mae"] = float(np.mean(np.abs(g["point"].to_numpy(np.float64) - y[m])))
        out[key] = rec
    return out


def staleness_labels(days: FloatArr, edges: list[float]) -> NDArray[np.str_]:
    """Bucket labels ``<=7d``, ``8-30d`` (i.e. (7, 30]), ..., ``>180d``; NaN -> ``missing``."""
    names = [f"<={edges[0]:g}d"] + [f"{a:g}-{b:g}d" for a, b in pairwise(edges)]
    names.append(f">{edges[-1]:g}d")
    idx = np.searchsorted(np.asarray(edges, dtype=np.float64), np.nan_to_num(days, nan=0.0), side="left")
    lab = np.array([f"{i}:{names[i]}" for i in idx], dtype=object)  # index prefix keeps buckets sorted
    lab[~np.isfinite(days)] = f"{len(names)}:missing"
    return lab.astype(str)


def coverage_by_staleness(y: FloatArr, df: pd.DataFrame, cfg: AppConfig) -> dict[str, dict[str, float]]:
    """Coverage / width (bp) / MAE per staleness bucket (``evaluation.staleness_buckets_days``)."""
    keys = staleness_labels(df["staleness_days"].to_numpy(np.float64), cfg.evaluation.staleness_buckets_days)
    return _group_report(y, df, keys, cfg)


def coverage_by_period(y: FloatArr, df: pd.DataFrame, cfg: AppConfig) -> dict[str, dict[str, float]]:
    """Coverage / width (bp) / MAE per calendar period of the valuation date (``evaluation.period``)."""
    d = pd.to_datetime(df["as_of_date"], errors="coerce")
    keys = np.where(d.notna(), d.dt.to_period(cfg.evaluation.period).astype(str), "unknown").astype(str)
    return _group_report(y, df, keys, cfg)


def bootstrap_report(y: FloatArr, df: pd.DataFrame, base_point: FloatArr | None, cfg: AppConfig) -> dict[str, object]:
    """Seeded percentile bootstrap over held-out rows (``evaluation.bootstrap_resamples``)."""
    e = cfg.evaluation
    n = len(y)
    if e.bootstrap_resamples == 0 or n < 2:
        return {"resamples": 0}
    rng = np.random.default_rng(cfg.seed)
    err_m = np.abs(df["point"].to_numpy(np.float64) - y)
    both = np.isfinite(base_point) if base_point is not None else np.zeros(n, dtype=bool)
    diff = np.where(both, err_m - np.abs(np.nan_to_num(base_point) - y), 0.0) if base_point is not None else None
    inside = {level_label(lv): ((y >= df[f"lo_{level_label(lv)}"].to_numpy(np.float64))
                                & (y <= df[f"hi_{level_label(lv)}"].to_numpy(np.float64))).astype(np.float64)
              for lv in cfg.conformal.levels}
    stats: dict[str, list[float]] = {"mae_model": [], "mae_model_minus_baseline": [],
                                     **{f"cov_{k}": [] for k in inside}}
    for _ in range(e.bootstrap_resamples):
        idx = rng.integers(0, n, n)
        stats["mae_model"].append(float(err_m[idx].mean()))
        if diff is not None and both[idx].any():
            stats["mae_model_minus_baseline"].append(float(diff[idx].sum() / both[idx].sum()))
        for k, v in inside.items():
            stats[f"cov_{k}"].append(float(v[idx].mean()))
    q = [(1.0 - e.bootstrap_ci) / 2.0, 1.0 - (1.0 - e.bootstrap_ci) / 2.0]
    out: dict[str, object] = {"resamples": e.bootstrap_resamples, "ci": e.bootstrap_ci, "seed": cfg.seed}
    for k, draws in stats.items():
        if draws:
            out[k] = [float(x) for x in np.quantile(np.asarray(draws), q)]
    return out


def pit_bins(y: FloatArr, df: pd.DataFrame, cfg: AppConfig) -> list[dict[str, float]]:
    """Share of truths between consecutive predicted quantiles vs the share expected (PIT histogram)."""
    grid = quantile_grid(df, cfg)
    qs = sorted(grid)
    knots = np.column_stack([grid[q] for q in qs])
    idx = (y[:, None] > knots).sum(axis=1)
    observed = np.bincount(idx, minlength=len(qs) + 1) / max(len(y), 1)
    edges = [0.0, *qs, 1.0]
    return [{"lo": edges[i], "hi": edges[i + 1], "observed": float(observed[i]), "expected": edges[i + 1] - edges[i]}
            for i in range(len(edges) - 1)]


def last_trade_report(y: FloatArr, df: pd.DataFrame, cfg: AppConfig) -> dict[str, object]:
    """Held-out rows whose bond traded earlier (<= last_trade.max_age_days): naive vs model vs final."""
    prev = df["own_last_price"].to_numpy(np.float64)
    has = np.isfinite(prev)
    if not has.any():
        return {"n": 0, "note": "no held-out row has an earlier trade of the same bond "
                                f"within last_trade.max_age_days={cfg.last_trade.max_age_days}"}
    g, yy = df[has], y[has]
    mp = g["model_point"].to_numpy(np.float64)
    ok_m = np.isfinite(mp)
    out: dict[str, object] = {
        "n": int(has.sum()),
        "n_routed": int((g["method"] == "last_trade").sum()),
        "max_age_days": cfg.last_trade.max_age_days,
        "mae_naive_last_price": float(np.mean(np.abs(prev[has] - yy))),
        "mae_model_only": float(np.mean(np.abs(mp[ok_m] - yy[ok_m]))) if ok_m.any() else None,
        "mae_final": float(np.mean(np.abs(g["point"].to_numpy(np.float64) - yy))),
        "coverage_final": {level_label(lv): coverage(yy, g[f"lo_{level_label(lv)}"].to_numpy(np.float64),
                                                     g[f"hi_{level_label(lv)}"].to_numpy(np.float64))
                           for lv in cfg.conformal.levels},
    }
    return out
