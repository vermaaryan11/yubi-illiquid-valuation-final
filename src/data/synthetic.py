"""Seeded SYNTHETIC bond-price generator with known ground truth.

All generated data is synthetic (ids are prefixed ``SYN``). It is used by tests, shift
experiments and -- because no organiser sample was provided -- to create
``data/sample/``. The generating process:

* base yield: daily random walk around ``base_yield``;
* credit spread: convex in rating notch, rising with sqrt(tenor), plus sector, issuer-type,
  seniority and issue-size effects;
* idiosyncratic noise: heteroscedastic, sd grows with staleness (days since last trade);
* optional regime shift for the last ``1 - shift_start_frac`` of the period: spread level
  up by ``shift_spread_add`` and noise multiplied by ``shift_noise_mult``.

Structural coefficients below define the *simulator*, not the model: the pipeline never
sees them. They are deliberately different in shape from anything the model assumes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.pricing import price_from_yield

_SECTORS = {
    "nbfc": 0.0060,
    "banking": 0.0010,
    "infrastructure": 0.0040,
    "power": 0.0030,
    "manufacturing": 0.0020,
    "real_estate": 0.0080,
    "psu_utility": -0.0010,
}
_ISSUERS = {"psu": -0.0030, "private": 0.0015, "bank": -0.0005}
_SENIORITY = {"senior_secured": -0.0015, "senior_unsecured": 0.0, "subordinated": 0.0060}


@dataclass(frozen=True)
class SyntheticData:
    """Generated input frame (as the pipeline would read it) and hidden ground truth."""

    frame: pd.DataFrame
    truth: pd.DataFrame  # bond_id, as_of_date, true_price for EVERY row (incl. unlabelled)


def generate(
    cfg: AppConfig,
    seed: int | None = None,
    n_bonds: int | None = None,
    regime_shift: bool | None = None,
    n_unlabelled: int | None = None,
) -> SyntheticData:
    """Generate a synthetic dataset; identical arguments => identical output."""
    s = cfg.synthetic
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    n = s.n_bonds if n_bonds is None else n_bonds
    n_unl = min(s.n_unlabelled if n_unlabelled is None else n_unlabelled, n)
    shift = s.regime_shift if regime_shift is None else regime_shift

    day = np.sort(rng.integers(0, s.n_days, size=n))
    base_path = s.base_yield + np.cumsum(rng.normal(0.0, s.base_yield_vol, size=s.n_days))
    base = base_path[day]

    n_notches = min(13, len(cfg.data.rating_scale))  # AAA .. BB- range of a typical book
    notch_p = np.exp(-0.28 * np.arange(n_notches))
    rating_ord = rng.choice(n_notches, size=n, p=notch_p / notch_p.sum())
    sector = rng.choice(sorted(_SECTORS), size=n)
    issuer = rng.choice(sorted(_ISSUERS), size=n, p=[0.3, 0.2, 0.5])
    senior = rng.choice(sorted(_SENIORITY), size=n, p=[0.55, 0.3, 0.15])
    tenor = rng.uniform(0.25, 15.0, size=n)
    size = np.exp(rng.normal(np.log(500.0), 0.9, size=n))
    stale = np.minimum(rng.exponential(60.0, size=n), 720.0)

    spread = (
        0.0055 * np.exp(0.17 * rating_ord)
        + 0.0012 * np.sqrt(tenor)
        + np.vectorize(_SECTORS.get)(sector)
        + np.vectorize(_ISSUERS.get)(issuer)
        + np.vectorize(_SENIORITY.get)(senior)
        - 0.0006 * np.log(size / 500.0)
    )
    sd = s.noise_spread * (1.0 + s.staleness_noise_mult * stale / 365.0)
    if shift:
        late = day >= int(s.shift_start_frac * s.n_days)
        spread = spread + np.where(late, s.shift_spread_add, 0.0)
        sd = sd * np.where(late, s.shift_noise_mult, 1.0)
    y = base + spread + rng.normal(0.0, 1.0, size=n) * sd
    coupon = np.round(100 * (base + spread + rng.normal(0, 0.004, size=n)), 2).clip(0.0, None)
    price = price_from_yield(y, coupon, tenor, cfg.pricing)

    start = pd.Timestamp(s.start_date)
    as_of = start + pd.to_timedelta(day, unit="D")
    maturity = as_of + pd.to_timedelta(np.round(tenor * 365.25), unit="D")
    ids = np.array([f"SYN{i:06d}" for i in range(n)])
    scale = cfg.data.rating_scale
    frame = pd.DataFrame(
        {
            cfg.data.id_col: ids,
            cfg.data.date_col: as_of.strftime("%Y-%m-%d"),
            cfg.data.maturity_col: maturity.strftime("%Y-%m-%d"),
            cfg.data.rating_col: [scale[i] for i in rating_ord],
            "sector": sector,
            "issuer_type": issuer,
            "seniority": senior,
            cfg.data.coupon_col: coupon,
            cfg.data.issue_size_col: np.round(size, 1),
            cfg.data.staleness_col: np.round(stale).astype(int),
            cfg.data.target_col: np.round(price, 4),
        }
    )
    for col in (cfg.data.issue_size_col, cfg.data.staleness_col, "sector"):
        mask = rng.random(n) < s.missing_rate
        frame[col] = frame[col].astype(object)
        frame.loc[mask, col] = np.nan
    truth = pd.DataFrame(
        {"bond_id": ids, "as_of_date": frame[cfg.data.date_col], "true_price": np.round(price, 4)}
    )
    if n_unl:
        # Bonds to price are a random subset of the most recent period (they sit among
        # liquid trades of the same dates, as in a real end-of-day valuation run).
        recent = np.arange(int(n * (1.0 - s.unlabelled_recent_frac)), n)
        pick = rng.choice(recent, size=min(n_unl, len(recent)), replace=False)
        frame.loc[frame.index[np.sort(pick)], cfg.data.target_col] = np.nan
    return SyntheticData(frame=frame, truth=truth)
