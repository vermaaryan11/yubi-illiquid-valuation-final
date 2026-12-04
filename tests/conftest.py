"""Shared fixtures: small SYNTHETIC datasets and a cached evaluated run (keeps `make test` fast)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import settings

from src.config import AppConfig, load_config
from src.data.schema import validate_frame
from src.data.synthetic import generate
from src.features.builders import FeatureBuilder
from src.pipeline import RunResult, evaluate, predict
from src.runner import run

# No on-disk example database: tests stay reproducible and work on a read-only checkout
# (the Docker image runs as a non-root user without write access to /app).
settings.register_profile("repo", database=None, derandomize=True)
settings.load_profile("repo")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "default.yaml"
FAST = {"model.max_iter": 40}  # fewer boosting rounds keep tests quick; logic unchanged


def fast_cfg(**overrides: object) -> AppConfig:
    """Default config with test-speed model size plus extra dotted overrides."""
    return load_config(CONFIG, {**FAST, **overrides})


def synth(cfg: AppConfig, n: int = 2500, seed: int = 7, shift: bool = False, n_unl: int = 150) -> pd.DataFrame:
    """A synthetic input frame (strings as read from CSV are not required by validate_frame)."""
    return generate(cfg, seed=seed, n_bonds=n, regime_shift=shift, n_unlabelled=n_unl).frame


def static_of(cfg: AppConfig, df: pd.DataFrame) -> pd.DataFrame:
    """Validated + static-feature frame for direct pipeline calls."""
    return FeatureBuilder(cfg).static(validate_frame(df.astype(str).replace("nan", ""), cfg).df)


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write an input CSV like an organiser file would be."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


@dataclass
class Evaluated:
    cfg: AppConfig
    frame: pd.DataFrame
    eval: RunResult
    pred: RunResult


@pytest.fixture(scope="session")
def cfg() -> AppConfig:
    return fast_cfg()


@pytest.fixture(scope="session")
def evaluated(cfg: AppConfig) -> Evaluated:
    """One evaluated + predicted run on EXCHANGEABLE synthetic data.

    No regime shift and no base-yield drift, so rows are exchangeable in time -- the
    setting in which the conformal guarantee is exact and binomial bands apply.
    """
    df = synth(fast_cfg(**{"synthetic.base_yield_vol": 0.0}), n=3000, seed=11)
    st = static_of(cfg, df)
    return Evaluated(cfg=cfg, frame=df, eval=evaluate(cfg, st), pred=predict(cfg, st))


def run_files(cfg: AppConfig, df: pd.DataFrame, tmp: Path, mode: str = "both") -> tuple[dict, Path]:
    """Run the full file-based pipeline; returns metrics and the output dir."""
    inp = write_csv(df, tmp / "in.csv")
    out = tmp / "out"
    return run(cfg, inp, out, mode), out
