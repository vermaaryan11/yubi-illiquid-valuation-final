"""Calibration diagnostics: reliability curve and binomial tolerance bands."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AppConfig, level_label
from src.evaluation.metrics import coverage

FloatArr = NDArray[np.float64]


def binomial_halfwidth(p: float, n: int, z: float = 3.0) -> float:
    """``z`` standard errors of a binomial proportion: z * sqrt(p(1-p)/n)."""
    return z * math.sqrt(p * (1.0 - p) / n) if n > 0 else math.inf


def conformal_band(p: float, n_test: int, n_cal: int, z: float = 3.0) -> float:
    """Tolerance for empirical coverage of split conformal on ``n_test`` points.

    Coverage conditional on the calibration set is Beta-distributed with variance
    ~ p(1-p)/(n_cal+2); the test sample adds binomial variance p(1-p)/n_test.
    """
    if n_test <= 0 or n_cal <= 0:
        return math.inf
    return z * math.sqrt(p * (1.0 - p) * (1.0 / n_test + 1.0 / (n_cal + 2)))


def reliability(y: FloatArr, df: pd.DataFrame, cfg: AppConfig, prefix: str = "") -> list[tuple[float, float]]:
    """(nominal, empirical) coverage pairs for every configured level."""
    out = []
    for lv in cfg.conformal.levels:
        lab = level_label(lv)
        lo = df[f"{prefix}lo_{lab}"].to_numpy(np.float64)
        hi = df[f"{prefix}hi_{lab}"].to_numpy(np.float64)
        out.append((lv, coverage(y, lo, hi)))
    return out


def coverage_by_group(y: FloatArr, df: pd.DataFrame, by: str, cfg: AppConfig) -> dict[str, dict[str, float]]:
    """Coverage per value of column ``by`` (e.g. confidence_flag, method)."""
    res: dict[str, dict[str, float]] = {}
    for key, g in sorted(df.assign(_y=y).groupby(by), key=lambda kv: str(kv[0])):
        res[str(key)] = {"n": float(len(g))}
        for lv in cfg.conformal.levels:
            lab = level_label(lv)
            lo, hi = g[f"lo_{lab}"].to_numpy(), g[f"hi_{lab}"].to_numpy()
            res[str(key)][f"cov_{lab}"] = coverage(g["_y"].to_numpy(), lo, hi)
    return res
