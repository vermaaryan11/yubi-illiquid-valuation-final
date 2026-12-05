"""System invariants. Each test name is the invariant it proves (see the README "Guarantees" table)."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import level_label
from src.conformal.cqr import cqr_interval, cqr_scores
from src.conformal.mondrian import MondrianCalibrator
from src.data.split import time_split
from src.evaluation.calibration import binomial_halfwidth, conformal_band
from src.evaluation.metrics import coverage, segment_coverage
from src.features.builders import FeatureBuilder
from src.io.writer import output_columns, validate_output
from src.model.last_trade import own_last_trade
from src.model.target import to_price
from src.pipeline import evaluate, predict_rows
from src.pricing import price_from_yield
from tests.conftest import ROOT, Evaluated, fast_cfg, repeat_trades, run_files, static_of, synth


# ---------------------------------------------------------------- leakage
def test_no_time_leakage(evaluated: Evaluated) -> None:
    cfg = evaluated.cfg
    st = static_of(cfg, evaluated.frame)
    lab = st[st["label_valid"]].reset_index(drop=True)
    sp = time_split(lab["as_of"], lab["bond_id"], cfg.split)
    d = lab["as_of"]
    assert d.iloc[sp.train].max() < d.iloc[sp.calib].min() < d.iloc[sp.test].min()
    assert d.iloc[sp.calib].max() < d.iloc[sp.test].min()
    # Without the bond policy masking anything, splits must be a disjoint, exhaustive,
    # strictly ordered partition of the labelled rows.
    allow = fast_cfg(**{"split.bond_policy": "allow"}).split
    sa = time_split(lab["as_of"], lab["bond_id"], allow)
    parts = [sa.train, sa.calib, sa.test]
    assert sum(len(p) for p in parts) == len(lab) == len(np.unique(np.concatenate(parts)))
    for earlier, later in itertools.pairwise(parts):
        assert d.iloc[earlier].max() < d.iloc[later].min()

    # Perturb every label after a cut-off date and append new future rows:
    # features for rows dated <= cut-off must be bit-identical.
    cut = d.sort_values().iloc[len(d) // 2]
    fb = FeatureBuilder(cfg).fit(lab)
    early = lab[lab["as_of"] <= cut]
    base = fb.transform(early, fb.build_history(lab))
    future = lab["as_of"] > cut
    pert = lab.copy()
    pert.loc[future, "price"] = pert.loc[future, "price"] * 0.5
    extra = pert[future].head(50).assign(bond_id=lambda f: f["bond_id"] + "_new", _row=lambda f: f["_row"] + 10**6)
    pert = pd.concat([pert, extra], ignore_index=True)
    after = fb.transform(early, fb.build_history(pert))
    cols = fb.feature_columns()
    pd.testing.assert_frame_equal(base[cols].reset_index(drop=True), after[cols].reset_index(drop=True))

    # Own label (leave-one-out, including the second-order path through other bonds' spreads):
    # perturbing ONE row's price never changes that row's own features. Same-day labels of
    # OTHER bonds are allowed (spec: information dated <= t).
    hist = fb.build_history(lab)
    order = lab.sort_values(["as_of", "bond_id"]).index
    for r in order[len(order) // 2::max(1, len(order) // 20)][:10]:
        pert_r = lab.copy()
        pert_r.loc[r, "price"] = pert_r.loc[r, "price"] * 3.0
        a = fb.transform(lab.loc[[r]], hist)[cols].reset_index(drop=True)
        b = fb.transform(lab.loc[[r]], fb.build_history(pert_r))[cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)

    # With include_same_day=false the information set is strictly earlier dates: perturbing
    # every label dated exactly `cut` leaves those rows' features unchanged.
    strict = fast_cfg(**{"features.include_same_day": False})
    fbs = FeatureBuilder(strict).fit(lab)
    same = lab["as_of"] == cut
    pert2 = lab.copy()
    pert2.loc[same, "price"] = pert2.loc[same, "price"] * 3.0
    a = fbs.transform(lab[same], fbs.build_history(lab))[cols].reset_index(drop=True)
    b = fbs.transform(lab[same], fbs.build_history(pert2))[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)

    # Own-last-trade route: the carried trade is strictly earlier, so perturbing every label dated
    # >= d (the rows' own labels included) never changes what rows dated d carry.
    rcfg = fast_cfg(**{"split.bond_policy": "allow"})
    rep = static_of(rcfg, repeat_trades(rcfg, n_bonds=150))
    rep = rep[rep["label_valid"]].reset_index(drop=True)
    fbr = FeatureBuilder(rcfg).fit(rep)
    hist_r = fbr.build_history(rep).frame
    max_age = rcfg.last_trade.max_age_days
    has_own = np.isfinite(own_last_trade(rep["bond_id"], rep["day"], hist_r, max_age).price)
    d0 = rep.loc[has_own, "day"].value_counts().idxmax()
    q = rep[rep["day"] == d0]
    pert3 = rep.copy()
    pert3.loc[pert3["day"] >= d0, "price"] = pert3.loc[pert3["day"] >= d0, "price"] * 1.5
    a3 = own_last_trade(q["bond_id"], q["day"], hist_r, max_age)
    b3 = own_last_trade(q["bond_id"], q["day"], fbr.build_history(pert3).frame, max_age)
    assert np.isfinite(a3.price).any()
    np.testing.assert_array_equal(a3.price, b3.price)
    np.testing.assert_array_equal(a3.spread, b3.spread)


# ---------------------------------------------------------------- coverage
def test_coverage_within_tolerance(evaluated: Evaluated, tmp_path: Path) -> None:
    cfg, res = evaluated.cfg, evaluated.eval
    assert res.truth is not None
    assert res.engine is not None
    n, n_cal = len(res.truth), res.engine.n_calibration
    for lv in cfg.conformal.levels:
        lab = level_label(lv)
        cov = coverage(res.truth, res.predictions[f"lo_{lab}"].to_numpy(), res.predictions[f"hi_{lab}"].to_numpy())
        # Spec band: nominal +/- 3*sqrt(p(1-p)/n) ...
        assert abs(cov - lv) <= binomial_halfwidth(lv, n), (lv, cov, n)
        # ... and never below 1-alpha by more than the calibration-aware band (one-sided guarantee)
        assert cov >= lv - conformal_band(lv, n, n_cal), (lv, cov)
    # Shipped sample (time-split, mild non-stationarity): documented looser band.
    sample = pd.read_csv(ROOT / "data" / "sample" / "synthetic_bonds.csv", dtype=str)
    metrics, _ = run_files(cfg, sample, tmp_path, mode="evaluate")
    tol = cfg.evaluation.sample_coverage_tolerance
    for lab, rec in metrics["evaluation"]["model"]["levels"].items():
        assert abs(rec["coverage"] - rec["nominal"]) <= tol, (lab, rec)


def test_per_segment_coverage(evaluated: Evaluated) -> None:
    cfg, res = evaluated.cfg, evaluated.eval
    assert res.truth is not None
    rows = segment_coverage(res.truth, res.predictions, cfg)
    assert rows, "expected at least one segment with n >= min_segment_report_n"
    # Each segment's qhat comes from >= min_segment_n calibration points, so the band adds that
    # Beta variance to the binomial test variance (see evaluation.calibration.conformal_band).
    n_cal = cfg.conformal.min_segment_n
    for r in rows:
        for lv in cfg.conformal.levels:
            cov = r[f"cov_{level_label(lv)}"]
            assert abs(cov - lv) <= conformal_band(lv, int(r["n"]), n_cal), (r, lv)


def test_conformal_finite_sample_guarantee() -> None:
    """Repeated exchangeable draws, deliberately mis-specified base quantiles: CQR still covers."""
    cfg = fast_cfg()
    rng = np.random.default_rng(123)
    reps, n_cal, n_test = 300, 80, 80
    for lv in cfg.conformal.levels:
        alpha = 1 - lv
        covs = []
        for _ in range(reps):
            x = rng.uniform(0, 1, n_cal + n_test)
            y = 2 * x + rng.normal(0, 0.2 + x, len(x))      # heteroscedastic
            lo, hi = 2 * x - 0.1, 2 * x + 0.1                 # far too narrow on purpose
            keys = [np.array(["*"] * n_cal)] * 3
            cal = MondrianCalibrator(cfg.conformal, alpha).fit(cqr_scores(lo[:n_cal], hi[:n_cal], y[:n_cal]), keys)
            q = cal.lookup([np.array(["*"] * n_test)] * 3).qhat
            a, b = cqr_interval(lo[n_cal:], hi[n_cal:], q)
            covs.append(coverage(y[n_cal:], a, b))
        tol = 3 * np.sqrt(lv * (1 - lv) / (reps * n_test))
        assert np.mean(covs) >= lv - tol, (lv, np.mean(covs))
        # and not trivially wide: upper bound 1 - alpha + 1/(n+1) holds on average
        assert np.mean(covs) <= lv + 1 / (n_cal + 1) + tol + 0.01


def test_shift_adaptation() -> None:
    """Under a regime shift after calibration, ACI moves 90% coverage toward nominal."""
    base = fast_cfg()
    gamma = base.conformal.aci_gamma if base.conformal.aci_gamma > 0 else 0.05
    df = synth(base, n=3000, seed=21, shift=True, n_unl=0)
    covs = {}
    for g in (0.0, gamma):
        cfg = fast_cfg(**{"conformal.aci_gamma": g})
        res = evaluate(cfg, static_of(cfg, df))
        assert res.truth is not None
        covs[g] = coverage(res.truth, res.predictions["lo_90"].to_numpy(), res.predictions["hi_90"].to_numpy())
    assert covs[0.0] < 0.9                                  # the shift really breaks plain CQR
    assert covs[gamma] > covs[0.0]                          # ACI adapts ...
    assert abs(covs[gamma] - 0.9) < abs(covs[0.0] - 0.9)    # ... toward the nominal level


# ---------------------------------------------------------------- interval shape
def _check_nested(df: pd.DataFrame, levels: list[float]) -> None:
    p = df["point"].to_numpy()
    lo_prev, hi_prev = p, p
    for lv in sorted(levels):
        lo, hi = df[f"lo_{level_label(lv)}"].to_numpy(), df[f"hi_{level_label(lv)}"].to_numpy()
        assert (lo <= lo_prev + 1e-12).all() and (hi >= hi_prev - 1e-12).all()
        lo_prev, hi_prev = lo, hi


def test_intervals_nested(evaluated: Evaluated) -> None:
    _check_nested(evaluated.eval.predictions, evaluated.cfg.conformal.levels)
    _check_nested(evaluated.pred.predictions, evaluated.cfg.conformal.levels)


def test_width_grows_with_sparsity(evaluated: Evaluated) -> None:
    cfg = evaluated.cfg
    eng, sp = evaluated.eval.engine, evaluated.eval.splits
    assert eng is not None
    test = sp["test"]
    known = pd.concat([sp["train"], sp["calib"], test])  # walk-forward context

    def width(score: pd.DataFrame, hist: pd.DataFrame) -> float:
        p = predict_rows(eng, score, hist)
        return float((p["hi_90"] - p["lo_90"]).mean())

    full = width(test, known)
    # (1) fewer comparables: thin the history to 5%
    thin = known.sample(frac=0.05, random_state=cfg.seed)
    assert width(test, thin) > full
    # (2) more noise: staler quotes
    stale = test.assign(staleness_days=test["staleness_days"] + 300)
    assert width(stale, known) > full
    # (3) OOD rows are wider than in-distribution rows (same bonds, flagged via unseen sector)
    ood = test.assign(sector="never_seen_sector")
    p_ood = predict_rows(eng, ood, known)
    assert (p_ood["confidence_flag"] == "low").all()
    assert float((p_ood["hi_90"] - p_ood["lo_90"]).mean()) > full


def test_rating_monotonicity(evaluated: Evaluated) -> None:
    """Same bond, worse rating (all else equal) => predicted price not higher, at every quantile."""
    cfg = evaluated.cfg
    eng, sp = evaluated.eval.engine, evaluated.eval.splits
    assert eng is not None
    lab = pd.concat([sp["train"], sp["calib"], sp["test"]])
    fb, model = eng.fitted.fb, eng.fitted.model
    assert model is not None
    x = fb.transform(sp["test"], fb.build_history(lab))
    x = x[x["has_history"]].head(200).reset_index(drop=True)
    prices = []
    for r in range(len(cfg.data.rating_scale)):
        xr = x.assign(rating_ord=float(r))
        q = model.predict(xr)
        prices.append(np.column_stack([to_price(xr, q[:, j], cfg) for j in range(q.shape[1])]))
    for better, worse in itertools.pairwise(prices):
        assert (worse <= better + 1e-9).all()


def test_yield_price_monotonicity(evaluated: Evaluated) -> None:
    cfg = evaluated.cfg
    rng = np.random.default_rng(0)
    c, t = rng.uniform(0, 15, 500), rng.uniform(0.01, 40, 500)
    y = rng.uniform(-0.01, 0.6, 500)
    assert (price_from_yield(y + 0.001, c, t, cfg.pricing) < price_from_yield(y, c, t, cfg.pricing)).all()
    # pipeline mapping: larger spread target => lower price
    x = pd.DataFrame({"coupon": c, "tenor_years": t, "market_level": np.full(500, 0.06)})
    assert (to_price(x, np.full(500, 0.02), cfg) < to_price(x, np.full(500, 0.01), cfg)).all()


# ---------------------------------------------------------------- reproducibility
def test_deterministic(tmp_path: Path) -> None:
    cfg = fast_cfg()
    df = synth(cfg, n=500, seed=3)
    m1, o1 = run_files(cfg, df, tmp_path / "a")
    m2, o2 = run_files(cfg, df, tmp_path / "b")
    for name in ("predictions.csv", "eval_predictions.csv", "diagnostics.csv"):
        assert (o1 / name).read_bytes() == (o2 / name).read_bytes(), name
    drop = ("timings_seconds", "throughput_rows_per_sec")
    assert {k: v for k, v in m1.items() if k not in drop} == {k: v for k, v in m2.items() if k not in drop}


def test_row_order_invariance(tmp_path: Path) -> None:
    cfg = fast_cfg()
    df = synth(cfg, n=700, seed=5)
    shuffled = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    _, o1 = run_files(cfg, df, tmp_path / "a", mode="predict")
    _, o2 = run_files(cfg, shuffled, tmp_path / "b", mode="predict")
    a = pd.read_csv(o1 / "predictions.csv").sort_values("bond_id").reset_index(drop=True)
    b = pd.read_csv(o2 / "predictions.csv").sort_values("bond_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    # and output rows follow input order
    order = shuffled[shuffled["price"].isna()]["bond_id"].tolist()
    assert pd.read_csv(o2 / "predictions.csv")["bond_id"].tolist() == order


# ---------------------------------------------------------------- safety
def _adversarial(cfg_df: pd.DataFrame) -> pd.DataFrame:
    df = cfg_df.astype(object).copy()
    n = len(df)
    bad = df.tail(12).copy()
    bad.iloc[0, bad.columns.get_loc("as_of_date")] = "not-a-date"
    bad.iloc[1, bad.columns.get_loc("maturity_date")] = "garbage"
    bad.iloc[2, bad.columns.get_loc("coupon")] = "NaN%"
    bad.iloc[3, bad.columns.get_loc("rating")] = "XYZ"
    bad.iloc[4, bad.columns.get_loc("price")] = "-50"
    bad.iloc[5, bad.columns.get_loc("price")] = "0"
    bad.iloc[6, bad.columns.get_loc("maturity_date")] = "1990-01-01"   # matured long ago
    bad.iloc[7, bad.columns.get_loc("maturity_date")] = "2150-01-01"   # extreme maturity
    bad.iloc[8, bad.columns.get_loc("coupon")] = "1e9"
    bad.iloc[9, bad.columns.get_loc("bond_id")] = ""
    bad.iloc[10, bad.columns.get_loc("days_since_last_trade")] = "-7"
    bad.iloc[11, bad.columns.get_loc("issue_size")] = "inf"
    bad["price"] = bad["price"].where(bad.index.isin(bad.index[4:6]), np.nan)
    bad["bond_id"] = [f"BAD{i}" if v != "" else "" for i, v in enumerate(bad["bond_id"])]
    bad.index = range(n, n + len(bad))
    return pd.concat([df, bad])


def test_outputs_finite_positive(evaluated: Evaluated, tmp_path: Path) -> None:
    cfg = evaluated.cfg
    for p in (evaluated.eval.predictions, evaluated.pred.predictions):
        validate_output(p[output_columns(cfg)], cfg)
    _, out = run_files(cfg, _adversarial(synth(cfg, n=900, seed=9)), tmp_path, mode="predict")
    df = pd.read_csv(out / "predictions.csv", keep_default_na=False)
    num = df[[c for c in output_columns(cfg) if c not in ("bond_id", "confidence_flag", "method")]]
    v = num.to_numpy(np.float64)
    assert np.isfinite(v).all() and (v > 0).all()


def test_no_crash_on_bad_rows(tmp_path: Path) -> None:
    cfg = fast_cfg()
    df = _adversarial(synth(cfg, n=900, seed=9))
    _, out = run_files(cfg, df, tmp_path, mode="predict")
    p = pd.read_csv(out / "predictions.csv", keep_default_na=False)
    bad = p[p["bond_id"].str.startswith("BAD") | (p["bond_id"] == "")]
    assert len(bad) == 12                       # every corrupt row got an output row
    by = bad.set_index("bond_id")
    assert by.loc["BAD0", "method"] == "fallback"   # unparseable date
    assert by.loc["BAD1", "method"] == "fallback"   # unparseable maturity
    assert (bad["confidence_flag"] == "low").sum() >= 8


def test_config_driven(evaluated: Evaluated, tmp_path: Path) -> None:
    cfg = evaluated.cfg
    df = synth(cfg, n=700, seed=4)
    # (a) a different level set changes the output schema and the intervals
    cfg99 = fast_cfg(**{
        "conformal.levels": [0.5, 0.8, 0.9, 0.99],
        "model.quantiles": [0.005, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.995],
        "uncertainty.fallback_yield_halfwidth": {"0.5": 0.01, "0.8": 0.02, "0.9": 0.03, "0.99": 0.06},
        "uncertainty.fallback_price_band": {"0.5": 0.1, "0.8": 0.2, "0.9": 0.3, "0.99": 0.5},
    })
    _, out = run_files(cfg99, df, tmp_path / "a", mode="predict")
    cols = pd.read_csv(out / "predictions.csv").columns.tolist()
    assert "lo_99" in cols and "lo_95" not in cols
    # (b) a threshold change changes behaviour
    _, o1 = run_files(cfg, df, tmp_path / "b", mode="predict")
    _, o2 = run_files(fast_cfg(**{"uncertainty.ood_widen_factor": 3.0}), df, tmp_path / "c", mode="predict")
    w1 = pd.read_csv(o1 / "predictions.csv").eval("hi_90 - lo_90").mean()
    w2 = pd.read_csv(o2 / "predictions.csv").eval("hi_90 - lo_90").mean()
    assert w2 > w1
    # (c) grep: no sample-specific literals in the pipeline source
    forbidden = [re.compile(r"SYN\d{3,}"), re.compile(r"\b(19|20)\d\d-\d\d-\d\d\b"),
                 re.compile(r"synthetic_bonds\.csv"), re.compile(r"truth_hidden")]
    allowed = {"sample.py"}   # the sample writer names its own files
    for f in sorted((ROOT / "src").rglob("*.py")):
        if f.name in allowed:
            continue
        text = f.read_text(encoding="utf-8")
        for pat in forbidden:
            assert not pat.search(text), f"{f.name} contains sample-specific literal {pat.pattern}"


def test_prices_within_undiscounted_cashflows(evaluated: Evaluated) -> None:
    """No output price (point or any bound) exceeds face + every remaining coupon, undiscounted."""
    cfg = evaluated.cfg
    f = cfg.pricing.coupon_frequency
    for p in (evaluated.eval.predictions, evaluated.pred.predictions):
        cap = cfg.pricing.face_value * (1 + p["coupon"] / (100.0 * f) * np.ceil(p["tenor_years"] * f))
        for col in ["point", *[c for c in p.columns if c.startswith(("lo_", "hi_"))]]:
            assert (p[col] <= cap + 1e-9).all(), col


def test_feature_list_is_config_driven(tmp_path: Path) -> None:
    """Rating can be dropped from the model with a config change only; unknown names are refused."""
    feats = [f for f in fast_cfg().model.features if f not in ("rating_ord", "rating_was_missing")]
    cfg = fast_cfg(**{"model.features": feats})
    res = evaluate(cfg, static_of(cfg, synth(cfg, n=900, seed=4)))
    assert res.engine is not None and res.engine.fitted.model is not None
    assert "rating_ord" not in res.engine.fitted.model.features
    assert res.truth is not None and np.isfinite(res.predictions["point"]).all()
    try:
        fast_cfg(**{"model.features": ["rating_ord", "not_a_feature"]})
    except ValueError as exc:
        assert "not_a_feature" in str(exc)
    else:
        raise AssertionError("unknown feature name accepted")
