"""Hidden data may be formatted differently: renamed/cased headers, extra columns, day-first
dates, decimal coupons, other price units, a last-trade date instead of staleness. Each variant
must give the same prices as the canonical file (up to unit conversion)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cli import main, parse_overrides
from src.data.schema import coupon_scale, infer_dayfirst, price_scale
from src.io.writer import output_columns
from tests.conftest import CONFIG, fast_cfg, run_files, synth

CFG = fast_cfg()
NUM = [c for c in output_columns(CFG) if c not in ("bond_id", "confidence_flag", "method")]


@pytest.fixture(scope="module")
def canonical(tmp_path_factory: pytest.TempPathFactory) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = synth(CFG, n=700, seed=31, n_unl=40)
    _, out = run_files(CFG, df, tmp_path_factory.mktemp("canon"), mode="predict")
    return df, pd.read_csv(out / "predictions.csv")


def _run(df: pd.DataFrame, tmp: Path) -> pd.DataFrame:
    _, out = run_files(CFG, df, tmp, mode="predict")
    return pd.read_csv(out / "predictions.csv")


def _same(a: pd.DataFrame, b: pd.DataFrame, scale: float = 1.0) -> None:
    assert a["bond_id"].tolist() == b["bond_id"].tolist()
    assert a["method"].tolist() == b["method"].tolist()
    assert a["confidence_flag"].tolist() == b["confidence_flag"].tolist()
    np.testing.assert_allclose(a[NUM].to_numpy() * scale, b[NUM].to_numpy(), rtol=1e-6, atol=1e-4)


def test_aliased_headers_extra_columns_and_order(canonical: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path) -> None:
    df, ref = canonical
    renamed = df.rename(columns={"bond_id": "ISIN", "as_of_date": "Trade Date", "maturity_date": "Maturity",
                                 "rating": "Credit Rating", "coupon": "Coupon Rate", "price": "Clean Price",
                                 "days_since_last_trade": "staleness"})
    renamed = renamed.assign(trader_note="n/a", desk="rates")[[*reversed(renamed.columns), "trader_note", "desk"]]
    _same(_run(renamed, tmp_path), ref)


def test_day_first_dates(canonical: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path) -> None:
    df, ref = canonical
    dmy = df.copy()
    for c in ("as_of_date", "maturity_date"):
        dmy[c] = pd.to_datetime(dmy[c]).dt.strftime("%d-%m-%Y")
    _same(_run(dmy, tmp_path), ref)


def test_decimal_coupons(canonical: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path) -> None:
    df, ref = canonical
    _same(_run(df.assign(coupon=df["coupon"].astype(float) / 100.0), tmp_path), ref)


def test_prices_as_fraction_of_par_return_input_units(
    canonical: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    df, ref = canonical
    out = _run(df.assign(price=df["price"].astype(float) / 100.0), tmp_path)
    assert float(out["point"].median()) < 2.0          # answered in the caller's units
    _same(out, ref, scale=100.0)


def test_staleness_from_last_trade_date(canonical: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path) -> None:
    df, ref = canonical
    stale = pd.to_numeric(df["days_since_last_trade"], errors="coerce")
    last = pd.to_datetime(df["as_of_date"]) - pd.to_timedelta(stale, unit="D")
    variant = df.drop(columns=["days_since_last_trade"]).assign(last_trade_date=last.dt.strftime("%Y-%m-%d"))
    _same(_run(variant, tmp_path), ref)


def test_single_date_cross_section(tmp_path: Path) -> None:
    """All bonds share ONE valuation date (today's liquid trades + today's illiquid bonds).

    There is no earlier history, so the engine must switch to cross-sectional mode
    (leave-one-out same-day comparables, bond-hash split) instead of falling back everywhere.
    """
    df = synth(fast_cfg(**{"synthetic.base_yield_vol": 0.0}), n=1500, seed=41, n_unl=100)
    as_of, mat = pd.to_datetime(df["as_of_date"]), pd.to_datetime(df["maturity_date"])
    day = pd.Timestamp("2024-06-28")
    df["as_of_date"] = day.strftime("%Y-%m-%d")
    df["maturity_date"] = (day + (mat - as_of)).dt.strftime("%Y-%m-%d")  # same tenor per bond
    m, out = run_files(CFG, df, tmp_path)
    pred = pd.read_csv(out / "predictions.csv")
    assert m["evaluation"]["calibration_mode"] == "cross_sectional"
    assert (pred["method"] == "model").mean() > 0.9           # not an all-fallback run
    cov90 = m["evaluation"]["model"]["levels"]["90"]["coverage"]
    assert abs(cov90 - 0.9) < 0.08, cov90


def test_years_to_maturity_instead_of_maturity_date(
    canonical: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    df, ref = canonical
    years = (pd.to_datetime(df["maturity_date"]) - pd.to_datetime(df["as_of_date"])).dt.days / 365.25
    _same(_run(df.drop(columns=["maturity_date"]).assign(**{"Residual Maturity": years}), tmp_path), ref)


def test_file_without_date_column(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = synth(fast_cfg(**{"synthetic.base_yield_vol": 0.0}), n=600, seed=43, n_unl=30)
    years = (pd.to_datetime(df["maturity_date"]) - pd.to_datetime(df["as_of_date"])).dt.days / 365.25
    snap = df.drop(columns=["as_of_date", "maturity_date"]).assign(tenor=years)
    inp = tmp_path / "snap.csv"
    snap.to_csv(inp, index=False)
    args = ["run", "--config", str(CONFIG), "--input", str(inp), "--out", str(tmp_path / "o"),
            "--set", "model.max_iter=20"]
    assert main(args) == 2                                    # no date: clear error with a hint
    assert "default_as_of_date" in capsys.readouterr().err
    assert main([*args, "--set", "data.default_as_of_date=2024-06-28"]) == 0
    pred = pd.read_csv(tmp_path / "o" / "predictions.csv")
    assert len(pred) == 30 and (pred["method"] != "fallback").all()


def test_unit_and_date_inference_rules() -> None:
    assert infer_dayfirst([pd.Series(["15-03-2024", "04-03-2024"])], "auto") is True
    assert infer_dayfirst([pd.Series(["03-15-2024", "03-04-2024"])], "auto") is False
    assert infer_dayfirst([pd.Series(["04-03-2024", "2024-01-31"])], "auto") is True   # ambiguous -> dayfirst
    assert infer_dayfirst([pd.Series(["15-03-2024"])], "monthfirst") is False          # explicit wins
    assert coupon_scale(pd.Series([0.075, 0.0, 0.12]), "auto") == 100.0
    assert coupon_scale(pd.Series([7.5, 0.0, 12.0]), "auto") == 1.0
    assert price_scale(pd.Series([0.97, 1.01]), 100.0, "auto", 0.75) == 100.0
    assert price_scale(pd.Series([985.0, 1010.0]), 100.0, "auto", 0.75) == 0.1
    assert price_scale(pd.Series([35.0, 60.0]), 100.0, "auto", 0.75) == 1.0             # distressed, not rescaled
    assert price_scale(pd.Series([0.97]), 100.0, "per_face", 0.75) == 1.0


def test_cli_set_overrides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert parse_overrides(["a.b=1", "c=[0.5, 0.9]", "d=text"]) == {"a.b": 1, "c": [0.5, 0.9], "d": "text"}
    inp = tmp_path / "in.csv"
    synth(CFG, n=500, seed=3, n_unl=20).to_csv(inp, index=False)
    base = ["run", "--config", str(CONFIG), "--input", str(inp), "--mode", "predict", "--set", "model.max_iter=20"]
    assert main([*base, "--out", str(tmp_path / "a")]) == 0
    assert main([*base, "--out", str(tmp_path / "b"), "--set", "uncertainty.ood_widen_factor=4.0"]) == 0
    w = [pd.read_csv(tmp_path / d / "predictions.csv").eval("hi_90 - lo_90").mean() for d in ("a", "b")]
    assert w[1] > w[0]
    assert main([*base, "--out", str(tmp_path / "c"), "--set", "no.such.key=1"]) == 2
    assert main([*base, "--out", str(tmp_path / "c"), "--set", "conformal.levels=[0.5, 0.99]"]) == 2
    assert "Traceback" not in capsys.readouterr().err
