"""Schema coercion, rating normalisation, imputation and was-missing flags."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import normalize_rating, validate_frame
from src.features.builders import FeatureBuilder
from tests.conftest import fast_cfg, synth

CFG = fast_cfg()


def test_rating_normalisation() -> None:
    scale = CFG.data.rating_scale
    assert normalize_rating("CRISIL AA+ (SO)", scale) == "AA+"
    assert normalize_rating(" bbb- ", scale) == "BBB-"
    assert normalize_rating("IND A1+", scale) is None
    assert normalize_rating(None, scale) is None
    assert normalize_rating(float("nan"), scale) is None


def test_imputation_uses_training_median_and_flags() -> None:
    df = synth(CFG, n=300, n_unl=0)
    df["issue_size"] = df["issue_size"].astype(float)
    df.loc[:9, "issue_size"] = np.nan
    clean = validate_frame(df, CFG).df
    fb = FeatureBuilder(CFG)
    s = fb.static(clean)
    fb.fit(s)
    out = fb.impute_frame(s)
    med = np.nanmedian(np.log1p(clean["issue_size"]))
    assert np.allclose(out.loc[:9, "log_issue_size"], med)
    assert (out.loc[:9, "issue_size_was_missing"] == 1).all()
    assert out["log_issue_size"].notna().all()


def test_all_missing_column_imputes_zero() -> None:
    df = synth(CFG, n=200, n_unl=0).assign(days_since_last_trade=np.nan)
    fb = FeatureBuilder(CFG)
    s = fb.static(validate_frame(df, CFG).df)
    out = fb.fit(s).impute_frame(s)
    assert (out["staleness_days"] == 0).all() and (out["staleness_was_missing"] == 1).all()


def test_unseen_category_maps_to_unknown_code() -> None:
    df = synth(CFG, n=200, n_unl=0)
    fb = FeatureBuilder(CFG)
    s = fb.static(validate_frame(df, CFG).df)
    fb.fit(s)
    s2 = s.copy()
    s2["sector"] = "space_mining"
    assert (fb.impute_frame(s2)["sector_code"] == 0).all()


def test_garbage_values_coerced_not_crashing() -> None:
    df = pd.DataFrame({
        "bond_id": ["x1", "", "x3"], "as_of_date": ["2022-01-01", "2022-01-02", "not a date"],
        "maturity_date": ["2027-01-01", "??", "2030-01-01"], "rating": ["AA", "ZZZ", "A"],
        "coupon": ["7.5", "abc", "-3"], "price": ["101", "-4", "inf"],
    })
    c = validate_frame(df, CFG)
    assert c.report.n_invalid_rows == 2         # empty id, bad date
    assert c.report.n_labelled == 1
    assert c.report.n_unknown_rating == 1
    assert c.df["coupon"].isna().sum() == 2      # 'abc' and negative
    assert set(c.report.added_missing_columns) >= {"sector", "issue_size"}
