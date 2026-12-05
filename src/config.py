"""Typed configuration loading and validation (pydantic v2).

Every tunable used anywhere in ``src`` is declared here and read from YAML;
modules never embed their own thresholds.
"""

from __future__ import annotations

from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Every numeric model feature the feature builder can produce; ``model.features`` picks a subset.
AVAILABLE_NUMERIC_FEATURES = (
    "rating_ord", "tenor_years", "coupon", "log_issue_size", "staleness_days",
    "market_level", "comp_count", "comp_spread_fine", "comp_spread", "comp_level",
    "coupon_was_missing", "issue_size_was_missing", "staleness_was_missing", "rating_was_missing",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    id_col: str
    date_col: str
    maturity_col: str
    target_col: str
    rating_col: str
    coupon_col: str
    optional_numeric: list[str]
    categorical: list[str]
    rating_scale: list[str] = Field(min_length=2)
    seniority_order: list[str]
    unknown_token: str
    issue_size_col: str
    staleness_col: str
    last_trade_date_col: str
    tenor_col: str
    default_as_of_date: str | None
    date_order: Literal["auto", "dayfirst", "monthfirst"]
    coupon_units: Literal["auto", "percent", "decimal"]
    column_aliases: dict[str, list[str]]

    @field_validator("default_as_of_date", mode="before")
    @classmethod
    def _iso_date(cls, v: object) -> object:
        """YAML reads an unquoted YYYY-MM-DD value as a date; normalise it to an ISO string."""
        return v.isoformat() if isinstance(v, date) else v

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        for col in (self.issue_size_col, self.staleness_col):
            if col not in self.optional_numeric:
                raise ValueError(f"data.{col} must be listed in data.optional_numeric")
        return self

    @property
    def required(self) -> list[str]:
        """Columns that must be present in every input file."""
        return [
            self.id_col,
            self.date_col,
            self.maturity_col,
            self.rating_col,
            self.coupon_col,
            self.target_col,
        ]


class PricingConfig(_Strict):
    face_value: float = Field(gt=0)
    coupon_frequency: int = Field(ge=1, le=12)
    price_convention: Literal["dirty", "clean"]
    min_tenor_years: float = Field(gt=0)
    max_tenor_years: float = Field(gt=0)
    yield_bounds: tuple[float, float]
    min_price: float = Field(gt=0)
    solver_iterations: int = Field(ge=20, le=200)
    price_units: Literal["auto", "per_face"]
    auto_scale_min_log10: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> PricingConfig:
        if not self.yield_bounds[0] < self.yield_bounds[1]:
            raise ValueError("pricing.yield_bounds must be increasing")
        if self.yield_bounds[0] <= -1.0:
            raise ValueError("pricing.yield_bounds lower bound must be > -1")
        if not self.min_tenor_years < self.max_tenor_years:
            raise ValueError("pricing.min_tenor_years must be < max_tenor_years")
        return self


class SplitConfig(_Strict):
    train_frac: float = Field(gt=0, lt=1)
    calib_frac: float = Field(gt=0, lt=1)
    min_rows_for_holdout: int = Field(ge=10)
    rolling_folds: int = Field(ge=2)
    bond_policy: Literal["drop_later", "allow"]
    min_distinct_dates: int = Field(ge=2)

    @model_validator(mode="after")
    def _check(self) -> SplitConfig:
        if self.train_frac + self.calib_frac >= 1.0:
            raise ValueError("split.train_frac + split.calib_frac must be < 1")
        return self


class FeaturesConfig(_Strict):
    tenor_bucket_edges: list[float] = Field(min_length=2)
    comparable_levels: list[list[str]] = Field(min_length=1)
    max_comparables: int = Field(ge=1)
    recency_halflife_days: float = Field(gt=0)
    market_window: int = Field(ge=1)
    min_comparables: int = Field(ge=1)
    include_same_day: bool

    @field_validator("tenor_bucket_edges")
    @classmethod
    def _increasing(cls, v: list[float]) -> list[float]:
        if any(b <= a for a, b in pairwise(v)):
            raise ValueError("tenor_bucket_edges must be strictly increasing")
        return v

    @field_validator("comparable_levels")
    @classmethod
    def _ends_global(cls, v: list[list[str]]) -> list[list[str]]:
        if v[-1] != []:
            raise ValueError("comparable_levels must end with [] (global level)")
        return v


class BaselineConfig(_Strict):
    enabled: bool


class ModelConfig(_Strict):
    target_space: Literal["spread", "yield", "log_price"]
    features: list[str] = Field(min_length=1)
    quantiles: list[float] = Field(min_length=3)
    max_iter: int = Field(ge=1)
    learning_rate: float = Field(gt=0, le=1)
    max_leaf_nodes: int = Field(ge=2)
    min_samples_leaf: int = Field(ge=1)
    l2_regularization: float = Field(ge=0)
    monotonic_rating: bool
    residual_over_baseline: bool

    @field_validator("features")
    @classmethod
    def _features(cls, v: list[str]) -> list[str]:
        unknown = [f for f in v if f not in AVAILABLE_NUMERIC_FEATURES]
        if unknown:
            raise ValueError(f"model.features has unknown names {unknown}; "
                             f"choose from {list(AVAILABLE_NUMERIC_FEATURES)}")
        if len(set(v)) != len(v):
            raise ValueError("model.features must not repeat a name")
        return v

    @field_validator("quantiles")
    @classmethod
    def _q(cls, v: list[float]) -> list[float]:
        if any(not 0 < q < 1 for q in v):
            raise ValueError("model.quantiles must lie in (0, 1)")
        if 0.5 not in v:
            raise ValueError("model.quantiles must include 0.5 (point estimate)")
        return sorted(set(v))


class ConformalConfig(_Strict):
    levels: list[float] = Field(min_length=1)
    segment_levels: list[list[str]] = Field(min_length=1)
    min_segment_n: int = Field(ge=1)
    shift_inflation: float = Field(ge=1.0)
    aci_gamma: float = Field(ge=0.0, le=1.0)
    normalize: bool
    evidence_count_weight: float = Field(ge=0)
    evidence_staleness_weight: float = Field(ge=0)
    infinite_qhat_inflation: float = Field(ge=1.0)

    @field_validator("levels")
    @classmethod
    def _levels(cls, v: list[float]) -> list[float]:
        if any(not 0 < lv < 1 for lv in v):
            raise ValueError("conformal.levels must lie in (0, 1)")
        return sorted(set(v))

    @field_validator("segment_levels")
    @classmethod
    def _ends_global(cls, v: list[list[str]]) -> list[list[str]]:
        if v[-1] != []:
            raise ValueError("conformal.segment_levels must end with [] (global)")
        return v


class UncertaintyConfig(_Strict):
    feature_percentile_bounds: tuple[float, float]
    ood_features: list[str]
    knn_k: int = Field(ge=1)
    knn_threshold_quantile: float = Field(gt=0, lt=1)
    knn_max_reference: int = Field(ge=10)
    max_staleness_days: float = Field(gt=0)
    ood_widen_factor: float = Field(ge=1.0)
    medium_if_comparable_level_at_least: int = Field(ge=0)
    fallback_yield_halfwidth: dict[str, float]
    fallback_price_band: dict[str, float]


class SyntheticConfig(_Strict):
    n_bonds: int = Field(ge=1)
    n_unlabelled: int = Field(ge=0)
    unlabelled_recent_frac: float = Field(gt=0, le=1)
    start_date: str
    n_days: int = Field(ge=2)
    base_yield: float
    base_yield_vol: float = Field(ge=0)
    noise_spread: float = Field(ge=0)
    staleness_noise_mult: float = Field(ge=0)
    missing_rate: float = Field(ge=0, lt=1)
    regime_shift: bool
    shift_start_frac: float = Field(gt=0, lt=1)
    shift_spread_add: float
    shift_noise_mult: float = Field(gt=0)


class LastTradeConfig(_Strict):
    enabled: bool
    max_age_days: int = Field(ge=1)
    min_calibration_n: int = Field(ge=1)


class EvaluationConfig(_Strict):
    sample_coverage_tolerance: float = Field(gt=0, lt=1)
    min_segment_report_n: int = Field(ge=1)
    staleness_buckets_days: list[float] = Field(min_length=1)
    period: Literal["M", "Q", "Y"]
    bootstrap_resamples: int = Field(ge=0)
    bootstrap_ci: float = Field(gt=0, lt=1)
    rate_shocks_bp: list[float]

    @field_validator("staleness_buckets_days")
    @classmethod
    def _increasing(cls, v: list[float]) -> list[float]:
        if any(b <= a for a, b in pairwise(v)):
            raise ValueError("evaluation.staleness_buckets_days must be strictly increasing")
        return v


class AppConfig(_Strict):
    seed: int
    data: DataConfig
    pricing: PricingConfig
    split: SplitConfig
    features: FeaturesConfig
    baseline: BaselineConfig
    model: ModelConfig
    conformal: ConformalConfig
    uncertainty: UncertaintyConfig
    last_trade: LastTradeConfig
    synthetic: SyntheticConfig
    evaluation: EvaluationConfig

    @model_validator(mode="after")
    def _cross(self) -> AppConfig:
        qs = set(self.model.quantiles)
        for lv in self.conformal.levels:
            a = (1 - lv) / 2
            if not any(abs(q - a) < 1e-9 for q in qs) or not any(
                abs(q - (1 - a)) < 1e-9 for q in qs
            ):
                raise ValueError(
                    f"conformal level {lv} needs quantiles {a:g} and {1 - a:g} in model.quantiles"
                )
            key = level_key(lv)
            if key not in self.uncertainty.fallback_yield_halfwidth:
                raise ValueError(f"uncertainty.fallback_yield_halfwidth missing level {key}")
            if key not in self.uncertainty.fallback_price_band:
                raise ValueError(f"uncertainty.fallback_price_band missing level {key}")
        return self


def level_key(level: float) -> str:
    """Canonical string key for a confidence level (0.9 -> '0.9')."""
    return f"{level:g}"


def level_label(level: float) -> str:
    """Column suffix for a confidence level (0.9 -> '90', 0.975 -> '97.5')."""
    return f"{level * 100:g}"


def load_config(path: str | Path, overrides: dict[str, object] | None = None) -> AppConfig:
    """Load and validate a YAML config, applying optional dotted-key overrides.

    ``overrides`` maps dotted paths (``"conformal.shift_inflation"``) to values; it is
    used by tests and benchmarks to prove behaviour is config-driven.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config {path} is not a mapping")
    for dotted, value in sorted((overrides or {}).items()):
        node = raw
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key: {dotted}")
        node[parts[-1]] = value
    return AppConfig.model_validate(raw)
