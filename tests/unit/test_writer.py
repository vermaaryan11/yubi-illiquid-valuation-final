"""Output contract: exact columns, fixed float format, validation of the CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.io.writer import output_columns, validate_output, write_predictions
from tests.conftest import fast_cfg

CFG = fast_cfg()


def _row(**kw: object) -> pd.DataFrame:
    base = {"bond_id": "B1", "point": 100.0, "lo_50": 99.0, "hi_50": 101.0, "lo_80": 98.0, "hi_80": 102.0,
            "lo_90": 97.0, "hi_90": 103.0, "lo_95": 96.0, "hi_95": 104.0,
            "confidence_flag": "high", "method": "model"}
    base.update(kw)
    return pd.DataFrame([base])


def test_columns_exact() -> None:
    assert output_columns(CFG) == ["bond_id", "point", "lo_50", "hi_50", "lo_80", "hi_80", "lo_90", "hi_90",
                                   "lo_95", "hi_95", "confidence_flag", "method"]


def test_write_format(tmp_path: Path) -> None:
    p = tmp_path / "o.csv"
    write_predictions(_row(point=100.123456789), p, CFG)
    text = p.read_bytes().decode()
    assert text.splitlines()[0] == ",".join(output_columns(CFG))
    assert "100.123457" in text and "\r" not in text


def test_empty_output_has_header(tmp_path: Path) -> None:
    p = tmp_path / "o.csv"
    write_predictions(pd.DataFrame(), p, CFG)
    assert p.read_text().strip() == ",".join(output_columns(CFG))


@pytest.mark.parametrize("bad", [
    {"point": float("nan")}, {"lo_95": -1.0}, {"lo_50": 100.5}, {"hi_95": 102.5},
    {"confidence_flag": "great"}, {"method": "magic"},
])
def test_validation_rejects(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        validate_output(_row(**bad), CFG)
