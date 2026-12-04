"""Edge cases: malformed files, degenerate sizes, odd values. The run must complete or exit cleanly."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cli import main
from src.io.writer import output_columns, validate_output
from tests.conftest import CONFIG, fast_cfg, run_files, synth

CFG = fast_cfg()
HEADER = (
    "bond_id,as_of_date,maturity_date,rating,sector,issuer_type,seniority,"
    "coupon,issue_size,days_since_last_trade,price\n"
)


def _cli(path: Path, tmp: Path) -> int:
    return main(["run", "--config", str(CONFIG), "--input", str(path), "--out", str(tmp / "o")])


def _preds(out: Path) -> pd.DataFrame:
    df = pd.read_csv(out / "predictions.csv", keep_default_na=False)
    if len(df):
        validate_output(df, CFG)
    return df


def test_empty_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "e.csv"
    p.write_text("")
    assert _cli(p, tmp_path) == 2
    assert "empty" in capsys.readouterr().err


def test_header_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "h.csv"
    p.write_text(HEADER)
    assert _cli(p, tmp_path) == 2
    assert "no data rows" in capsys.readouterr().err


def test_missing_required_column(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = synth(CFG, n=50).drop(columns=["maturity_date"])
    p = tmp_path / "m.csv"
    df.to_csv(p, index=False)
    assert _cli(p, tmp_path) == 2
    err = capsys.readouterr().err
    assert "maturity_date" in err and "Traceback" not in err


def test_missing_file(tmp_path: Path) -> None:
    assert _cli(tmp_path / "nope.csv", tmp_path) == 2


def test_single_bond_unlabelled(tmp_path: Path) -> None:
    df = synth(CFG, n=1, n_unl=1)
    _, out = run_files(CFG, df, tmp_path)
    p = _preds(out)
    assert len(p) == 1 and p.loc[0, "method"] == "fallback" and p.loc[0, "confidence_flag"] == "low"


def test_single_bond_labelled(tmp_path: Path) -> None:
    m, out = run_files(CFG, synth(CFG, n=1, n_unl=0), tmp_path)
    assert len(_preds(out)) == 0 and "skipped" in m["evaluation"]["note"]


def test_small_data_uses_rolling_origin(tmp_path: Path) -> None:
    m, out = run_files(CFG, synth(CFG, n=150, n_unl=20), tmp_path)
    assert len(_preds(out)) == 20
    assert "skipped" in m["evaluation"]["note"]


def test_all_nan_column(tmp_path: Path) -> None:
    df = synth(CFG, n=600, n_unl=40).assign(issue_size=np.nan, days_since_last_trade=np.nan)
    _, out = run_files(CFG, df, tmp_path, mode="predict")
    assert len(_preds(out)) == 40


def test_all_nan_coupon(tmp_path: Path) -> None:
    df = synth(CFG, n=600, n_unl=40).assign(coupon=np.nan)
    _, out = run_files(CFG, df, tmp_path, mode="predict")
    assert len(_preds(out)) == 40


def test_unseen_rating_and_sector(tmp_path: Path) -> None:
    df = synth(CFG, n=800, n_unl=30)
    unl = df["price"].isna()
    df.loc[unl, "sector"] = "asteroid_mining"
    df.loc[df.index[unl][:10], "rating"] = "NOT-RATED"
    _, out = run_files(CFG, df, tmp_path, mode="predict")
    p = _preds(out)
    assert len(p) == 30 and (p["confidence_flag"] == "low").all()


def test_duplicate_bonds(tmp_path: Path) -> None:
    df = synth(CFG, n=800, n_unl=30)
    dup = pd.concat([df, df.tail(30), df.head(50)], ignore_index=True)
    _, out = run_files(CFG, dup, tmp_path, mode="predict")
    p = _preds(out)
    assert len(p) == 30 and p["bond_id"].is_unique


def test_conflicting_duplicates_are_order_independent(tmp_path: Path) -> None:
    df = synth(CFG, n=800, n_unl=30)
    conflict = df.head(40).assign(price=lambda f: f["price"] * 1.01)
    a = pd.concat([df, conflict], ignore_index=True)
    b = pd.concat([conflict, df], ignore_index=True)
    _, oa = run_files(CFG, a, tmp_path / "a", mode="predict")
    _, ob = run_files(CFG, b, tmp_path / "b", mode="predict")
    pa = _preds(oa).sort_values("bond_id").reset_index(drop=True)
    pb = _preds(ob).sort_values("bond_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(pa, pb)


def test_maturity_in_past_and_extreme(tmp_path: Path) -> None:
    df = synth(CFG, n=800, n_unl=30)
    idx = df.index[df["price"].isna()]
    df.loc[idx[:5], "maturity_date"] = "2000-01-01"
    df.loc[idx[5:10], "maturity_date"] = "2299-12-31"
    _, out = run_files(CFG, df, tmp_path, mode="predict")
    p = _preds(out).set_index("bond_id")
    weird = df.loc[idx[:10], "bond_id"]
    assert (p.loc[weird, "confidence_flag"] == "low").all()


def test_zero_and_negative_price_are_priced_not_trained(tmp_path: Path) -> None:
    df = synth(CFG, n=800, n_unl=0)
    df.loc[df.index[-3:], "price"] = [0.0, -12.5, -0.0001]
    m, out = run_files(CFG, df, tmp_path, mode="predict")
    p = _preds(out)
    assert len(p) == 3 and m["input"]["n_labelled"] == 797


def test_extreme_values(tmp_path: Path) -> None:
    df = synth(CFG, n=800, n_unl=20)
    idx = df.index[df["price"].isna()]
    df["coupon"] = df["coupon"].astype(object)
    df["issue_size"] = df["issue_size"].astype(object)
    df.loc[idx[:4], "coupon"] = 500.0
    df.loc[idx[4:8], "issue_size"] = 1e15
    df.loc[idx[8:12], "days_since_last_trade"] = 100000
    _, out = run_files(CFG, df, tmp_path, mode="predict")
    assert len(_preds(out)) == 20


def test_ten_x_size_completes_in_time(tmp_path: Path) -> None:
    base = 700  # 10x the size of the standard test fixture; full-sample 10x stress is in benchmarks/
    df = synth(CFG, n=10 * base, n_unl=10 * 30)
    t0 = time.perf_counter()
    _, out = run_files(CFG, df, tmp_path, mode="predict")
    elapsed = time.perf_counter() - t0
    assert len(_preds(out)) == 300
    assert elapsed < 90, f"10x input took {elapsed:.1f}s"


def test_empty_prediction_set_writes_header(tmp_path: Path) -> None:
    _, out = run_files(CFG, synth(CFG, n=400, n_unl=0), tmp_path, mode="predict")
    assert (out / "predictions.csv").read_text().strip() == ",".join(output_columns(CFG))
