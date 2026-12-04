"""CSV loading with clear, specific errors (never a raw traceback for bad files)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import AppConfig
from src.data.schema import CleanFrame, DataValidationError, validate_frame


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read a CSV as strings (coercion happens in :mod:`src.data.schema`)."""
    p = Path(path)
    if not p.is_file():
        raise DataValidationError(f"input file not found: {p}")
    if p.stat().st_size == 0:
        raise DataValidationError(f"input file is empty: {p}")
    try:
        return pd.read_csv(p, dtype=str, keep_default_na=True, skip_blank_lines=True)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"input file is empty: {p}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"input file is not a readable CSV: {p} ({exc})") from exc


def load(path: str | Path, cfg: AppConfig) -> CleanFrame:
    """Read and validate an input file."""
    return validate_frame(read_raw(path), cfg)
