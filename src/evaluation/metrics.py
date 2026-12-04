"""Scoring rules for point estimates and prediction intervals (price space)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig, level_label

FloatArr = NDArray[np.float64]


def coverage(y: FloatArr, lo: FloatArr, hi: FloatArr) -> float:
    """Fraction of ``y`` inside the closed interval [lo, hi]."""
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else float("nan")


def pinball(y: FloatArr, pred: FloatArr, q: float) -> float:
    """Mean pinball (quantile) loss at level ``q``."""
    d = y - pred
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d))) if len(y) else float("nan")


def winkler(y: FloatArr, lo: FloatArr, hi: FloatArr, alpha: float) -> float:
    """Mean interval (Winkler) score: width + 2/alpha * miss distance. Lower is better."""
    if not len(y):
        return float("nan")
    pen = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return float(np.mean(hi - lo + pen))


def quantile_grid(df: pd.DataFrame, cfg: AppConfig, prefix: str = "") -> dict[float, FloatArr]:
    """Map each implied quantile level to its predicted price column."""
    grid = {0.5: df[f"{prefix}point"].to_numpy(np.float64)}
    for lv in cfg.conformal.levels:
        a = (1.0 - lv) / 2.0
        grid[a] = df[f"{prefix}lo_{level_label(lv)}"].to_numpy(np.float64)
        grid[1.0 - a] = df[f"{prefix}hi_{level_label(lv)}"].to_numpy(np.float64)
    return dict(sorted(grid.items()))


def crps_from_quantiles(y: FloatArr, grid: dict[float, FloatArr]) -> float:
    """CRPS approximated as 2 x the mean pinball loss over the available quantile grid."""
    return float(2.0 * np.mean([pinball(y, p, q) for q, p in grid.items()])) if len(y) else float("nan")


def interval_report(y: FloatArr, df: pd.DataFrame, cfg: AppConfig, prefix: str = "") -> dict[str, object]:
    """Coverage, width, Winkler score per level plus pinball, CRPS and MAE."""
    pt = df[f"{prefix}point"].to_numpy(np.float64)
    out: dict[str, object] = {"n": int(len(y)), "mae": float(np.mean(np.abs(y - pt))) if len(y) else float("nan")}
    levels = {}
    for lv in cfg.conformal.levels:
        lo = df[f"{prefix}lo_{level_label(lv)}"].to_numpy(np.float64)
        hi = df[f"{prefix}hi_{level_label(lv)}"].to_numpy(np.float64)
        w = hi - lo
        levels[level_label(lv)] = {
            "nominal": lv,
            "coverage": coverage(y, lo, hi),
            "mean_width": float(np.mean(w)) if len(w) else float("nan"),
            "median_width": float(np.median(w)) if len(w) else float("nan"),
            "winkler": winkler(y, lo, hi, 1.0 - lv),
        }
    out["levels"] = levels
    grid = quantile_grid(df, cfg, prefix)
    pin = {f"{q:g}": pinball(y, p, q) for q, p in grid.items()}
    out["pinball"] = pin
    out["mean_pinball"] = float(np.mean(list(pin.values())))
    out["crps_approx"] = crps_from_quantiles(y, grid)
    return out


def segment_coverage(y: FloatArr, df: pd.DataFrame, cfg: AppConfig) -> list[dict[str, object]]:
    """Coverage per (rating_bucket, tenor_bucket) segment with n >= min_segment_report_n."""
    rows = []
    work = df.assign(_y=y)
    for (rb, tb), g in sorted(work.groupby(["rating_bucket", "tenor_bucket"]), key=lambda kv: kv[0]):
        if len(g) < cfg.evaluation.min_segment_report_n:
            continue
        rec: dict[str, object] = {"rating_bucket": rb, "tenor_bucket": tb, "n": int(len(g))}
        for lv in cfg.conformal.levels:
            lab = level_label(lv)
            rec[f"cov_{lab}"] = coverage(g["_y"].to_numpy(), g[f"lo_{lab}"].to_numpy(), g[f"hi_{lab}"].to_numpy())
        rows.append(rec)
    return rows
