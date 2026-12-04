"""Time-split logic: ordering, date ties, bond policy, rolling-origin folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.split import (
    SplitError,
    assert_time_ordered,
    cross_sectional_split,
    rolling_origin_folds,
    time_split,
)
from tests.conftest import fast_cfg


def test_cross_sectional_split_is_deterministic_grouped_and_order_free() -> None:
    cfg = fast_cfg()
    ids = pd.Series([f"B{i % 400}" for i in range(1000)])  # repeated bonds
    sp = cross_sectional_split(ids, cfg.split)
    parts = [set(ids.iloc[p]) for p in (sp.train, sp.calib, sp.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert sum(len(p) for p in (sp.train, sp.calib, sp.test)) == len(ids)
    assert abs(len(parts[0]) / 400 - cfg.split.train_frac) < 0.08
    perm = np.random.default_rng(0).permutation(len(ids))
    sp2 = cross_sectional_split(ids.iloc[perm].reset_index(drop=True), cfg.split)
    assert set(ids.iloc[perm].iloc[sp2.train]) == parts[0]  # same bonds whatever the row order
    pm = cross_sectional_split(ids, cfg.split, with_test=False)
    assert len(pm.test) == 0 and len(pm.train) + len(pm.calib) == len(ids)


def _frame(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 200, n), unit="D")
    return pd.DataFrame({"as_of": d, "bond_id": [f"b{i}" for i in range(n)]})


def test_split_is_strictly_time_ordered_and_sized() -> None:
    cfg = fast_cfg()
    df = _frame()
    sp = time_split(df["as_of"], df["bond_id"], cfg.split)
    d = df["as_of"]
    assert d.iloc[sp.train].max() < d.iloc[sp.calib].min()
    assert d.iloc[sp.calib].max() < d.iloc[sp.test].min()
    assert abs(len(sp.train) / len(df) - cfg.split.train_frac) < 0.05
    assert len(sp.train) + len(sp.calib) + len(sp.test) == len(df)


def test_date_ties_never_straddle_a_boundary() -> None:
    cfg = fast_cfg()
    df = pd.DataFrame({"as_of": pd.to_datetime(["2020-01-01"] * 5 + ["2020-01-02"] * 5 + ["2020-01-03"] * 5),
                       "bond_id": [f"b{i}" for i in range(15)]})
    sp = time_split(df["as_of"], df["bond_id"], cfg.split)
    for part in (sp.train, sp.calib, sp.test):
        assert df["as_of"].iloc[part].nunique() == 1


def test_bond_policy_drop_later_removes_repeat_bonds() -> None:
    cfg = fast_cfg()
    df = _frame(300)
    df.loc[250:, "bond_id"] = "b0"  # b0 also lives in train
    sp = time_split(df["as_of"], df["bond_id"], cfg.split)
    tr = set(df["bond_id"].iloc[sp.train])
    assert "b0" in tr
    assert "b0" not in set(df["bond_id"].iloc[sp.calib]) | set(df["bond_id"].iloc[sp.test])
    sp2 = time_split(df["as_of"], df["bond_id"], fast_cfg(**{"split.bond_policy": "allow"}).split)
    assert len(sp2.train) + len(sp2.calib) + len(sp2.test) == len(df)


def test_predict_mode_has_no_test() -> None:
    cfg = fast_cfg()
    df = _frame()
    sp = time_split(df["as_of"], df["bond_id"], cfg.split, with_test=False)
    assert len(sp.test) == 0 and len(sp.train) + len(sp.calib) == len(df)


def test_too_small_raises() -> None:
    cfg = fast_cfg()
    df = _frame(2)
    with pytest.raises(SplitError):
        time_split(df["as_of"], df["bond_id"], cfg.split)


def test_rolling_origin_folds_are_ordered() -> None:
    df = _frame(120)
    folds = rolling_origin_folds(df["as_of"], 4)
    assert len(folds) == 4
    d = df["as_of"].to_numpy(dtype="datetime64[ns]")
    for tr, va in folds:
        assert_time_ordered(d, tr, va)
    assert [len(tr) for tr, _ in folds] == sorted(len(tr) for tr, _ in folds)


def test_assert_time_ordered_detects_overlap() -> None:
    d = np.array(["2020-01-02", "2020-01-01"], dtype="datetime64[ns]")
    with pytest.raises(SplitError):
        assert_time_ordered(d, np.array([0]), np.array([1]))
