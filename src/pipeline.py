"""End-to-end orchestration: fit -> calibrate -> predict, with stage guards and timings.

Two entry points:
* :func:`evaluate` - time split train | calib | test of the labelled rows; predicts the
  test slice walk-forward (a row dated t sees labels of other bonds dated <= t, never its
  own); the model is fitted on train only; returns predictions plus true prices.
* :func:`predict` - trains on all labelled rows except the most recent calibration slice,
  calibrates on that slice, and prices every unlabelled / invalid row.

With fewer than ``split.min_rows_for_holdout`` labelled rows, calibration uses pooled
rolling-origin folds (see :func:`src.data.split.rolling_origin_folds`).

When ``conformal.aci_gamma > 0`` the Mondrian margins are taken at a per-row working alpha
from Adaptive Conformal Inference (:mod:`src.conformal.aci`), driven by dated feedback scores:
the calibration slice, plus (in evaluation) earlier test rows -- always strictly before the
query's date.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.baseline.matrix import baseline_target
from src.config import AppConfig, level_label
from src.conformal.aci import AlphaPath, aci_path
from src.conformal.cqr import cqr_interval, cqr_scores
from src.conformal.mondrian import MondrianCalibrator
from src.data.split import SplitError, cross_sectional_split, rolling_origin_folds, time_split
from src.features.builders import FeatureBuilder, _group_keys, is_cross_sectional
from src.model.quantile import QuantileModel
from src.model.target import is_decreasing, to_price, to_target
from src.pricing import yield_from_price
from src.uncertainty.fallback import fallback_prices, guarded
from src.uncertainty.ood import OODDetector, widen

FloatArr = NDArray[np.float64]
log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------
def evidence_scale(x: pd.DataFrame, cfg: AppConfig) -> FloatArr:
    """Locally-weighted CQR scale: grows with fewer comparables and more staleness."""
    c = cfg.conformal
    if not c.normalize:
        return np.ones(len(x))
    n = x["comp_count"].to_numpy(np.float64)
    st = np.clip(x["staleness_days"].to_numpy(np.float64), 0, None)
    return 1.0 + c.evidence_count_weight / np.sqrt(1.0 + n) + c.evidence_staleness_weight * st / 365.0


def segment_keys(x: pd.DataFrame, cfg: AppConfig) -> list[NDArray[np.str_]]:
    """Mondrian segment keys at each configured hierarchy level (finest first)."""
    return [_group_keys(x, cols) for cols in cfg.conformal.segment_levels]


def _q_index(quantiles: list[float], q: float) -> int:
    return int(np.argmin(np.abs(np.asarray(quantiles) - q)))


def _level_bounds(qp: FloatArr, quantiles: list[float], level: float) -> tuple[FloatArr, FloatArr]:
    a = (1.0 - level) / 2.0
    return qp[:, _q_index(quantiles, a)], qp[:, _q_index(quantiles, 1.0 - a)]


def nest(point: FloatArr, bounds: dict[float, tuple[FloatArr, FloatArr]]) -> dict[float, tuple[FloatArr, FloatArr]]:
    """Enforce lo_95 <= ... <= lo_50 <= point <= hi_50 <= ... <= hi_95 by outward clipping."""
    out: dict[float, tuple[FloatArr, FloatArr]] = {}
    lo_prev, hi_prev = point, point
    for lv in sorted(bounds):
        lo, hi = bounds[lv]
        lo_prev = np.minimum(lo, lo_prev)
        hi_prev = np.maximum(hi, hi_prev)
        out[lv] = (lo_prev, hi_prev)
    return out


class Timer:
    """Accumulates wall-clock seconds per named stage (perf_counter)."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    def stage(self, name: str) -> _Stage:
        """Context manager timing one stage."""
        return _Stage(self, name)


class _Stage:
    def __init__(self, timer: Timer, name: str) -> None:
        self.timer, self.name = timer, name

    def __enter__(self) -> None:
        self.t0 = time.perf_counter()

    def __exit__(self, *exc: object) -> None:
        dt = time.perf_counter() - self.t0
        self.timer.seconds[self.name] = self.timer.seconds.get(self.name, 0.0) + dt


# ----------------------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------------------
@dataclass
class _Fitted:
    fb: FeatureBuilder
    model: QuantileModel | None
    train_x: pd.DataFrame


@dataclass
class Engine:
    """Fitted components needed to price new rows."""

    cfg: AppConfig
    fitted: _Fitted
    ood: OODDetector | None
    cal_model: dict[float, MondrianCalibrator]
    cal_base: dict[float, MondrianCalibrator]
    calibration_mode: str
    n_calibration: int
    feedback: pd.DataFrame = field(default_factory=pd.DataFrame)  # dated calibration scores (ACI)
    final_alpha: dict[str, float] = field(default_factory=dict)    # ACI state after last feedback
    timer: Timer = field(default_factory=Timer)


def _offset(x: pd.DataFrame, cfg: AppConfig) -> FloatArr:
    """Model offset in target space: the matrix baseline when modelling residuals, else 0."""
    if cfg.model.residual_over_baseline:
        return baseline_target(x, cfg)
    return np.zeros(len(x))


def model_quantiles(model: QuantileModel | None, x: pd.DataFrame, cfg: AppConfig) -> FloatArr | None:
    """Sorted target-space quantiles (offset added back); None if no model / no rows."""
    if model is None or len(x) == 0:
        return None
    return model.predict(x) + _offset(x, cfg)[:, None]


def _fit_components(cfg: AppConfig, train_static: pd.DataFrame, timer: Timer) -> _Fitted:
    with timer.stage("features_train"):
        fb = FeatureBuilder(cfg).fit(train_static)
        hist = fb.build_history(train_static)
        x = fb.transform(train_static, hist)
        y = to_target(x, x["price"].to_numpy(np.float64), cfg)
        ok = x["has_history"].to_numpy() & np.isfinite(y)
        x = x[ok].reset_index(drop=True)
        y = y[ok]
    model: QuantileModel | None = None
    y_fit = y - _offset(x, cfg)
    if np.isfinite(y_fit).sum() >= 2 * cfg.model.min_samples_leaf:
        with timer.stage("model_fit"):
            qm = QuantileModel(cfg, fb.feature_columns(), fb.categorical_columns())
            model = guarded("model_fit", lambda: qm.fit(x, y_fit), None)
    x = x.assign(_target=y)
    return _Fitted(fb=fb, model=model, train_x=x)


def _calibration_scores(
    cfg: AppConfig, fitted: _Fitted, fit_static: pd.DataFrame, cal_static: pd.DataFrame
) -> pd.DataFrame:
    """Scores of the calibration rows against a model fitted on ``fit_static`` only.

    Walk-forward context: a calibration row dated ``t`` may use labels of other bonds dated
    ``<= t`` (training *and* calibration rows) -- exactly what a test or live row sees -- but
    never its own label.
    """
    fb = fitted.fb
    hist = fb.build_history(pd.concat([fit_static, cal_static]))
    xc = fb.transform(cal_static, hist)
    yc = to_target(xc, xc["price"].to_numpy(np.float64), cfg)
    ok = xc["has_history"].to_numpy() & np.isfinite(yc)
    xc, yc = xc[ok].reset_index(drop=True), yc[ok]
    s = evidence_scale(xc, cfg)
    base = baseline_target(xc, cfg)
    cols: dict[str, object] = {}
    qp = model_quantiles(fitted.model, xc, cfg)
    for lv in cfg.conformal.levels:
        if qp is not None and fitted.model is not None:
            lo, hi = _level_bounds(qp, fitted.model.quantiles, lv)
            cols[f"m_{lv}"] = cqr_scores(lo, hi, yc, s)
        else:
            cols[f"m_{lv}"] = np.full(len(xc), np.nan)
        cols[f"b_{lv}"] = cqr_scores(base, base, yc, s)
    out = pd.DataFrame(cols)
    out["day"] = xc["day"].to_numpy(np.int64)
    for li, keys in enumerate(segment_keys(xc, cfg)):
        out[f"seg_{li}"] = keys
    return out


Calibrators = dict[float, MondrianCalibrator]


def _seg_columns(scores: pd.DataFrame, cfg: AppConfig) -> list[NDArray[np.str_]]:
    n_seg = len(cfg.conformal.segment_levels)
    if not len(scores):
        return [np.array([], dtype=str)] * n_seg
    return [scores[f"seg_{i}"].to_numpy(dtype=str) for i in range(n_seg)]


def aci_paths(cfg: AppConfig, cals: Calibrators, feedback: pd.DataFrame, prefix: str) -> dict[float, AlphaPath]:
    """ACI working-alpha path per level from feedback scores (``m_`` model / ``b_`` baseline)."""
    gamma = cfg.conformal.aci_gamma
    keys = _seg_columns(feedback, cfg)
    days = feedback["day"].to_numpy(np.int64) if len(feedback) else np.array([], dtype=np.int64)
    out = {}
    for lv in cfg.conformal.levels:
        s = feedback[f"{prefix}{lv}"].to_numpy(np.float64) if len(feedback) else np.array([])
        out[lv] = aci_path(cals[lv], days, s, keys, gamma)
    return out


def _calibrators(cfg: AppConfig, scores: pd.DataFrame) -> tuple[Calibrators, Calibrators]:
    """Mondrian calibrators per nominal level for the model (``m_``) and baseline (``b_``)."""
    empty = np.array([], dtype=np.float64)
    keys = _seg_columns(scores, cfg)
    cal_model: Calibrators = {}
    cal_base: Calibrators = {}
    for lv in cfg.conformal.levels:
        m = scores[f"m_{lv}"].to_numpy(np.float64) if len(scores) else empty
        b = scores[f"b_{lv}"].to_numpy(np.float64) if len(scores) else empty
        cal_model[lv] = MondrianCalibrator(cfg.conformal, 1.0 - lv).fit(m, keys)
        cal_base[lv] = MondrianCalibrator(cfg.conformal, 1.0 - lv).fit(b, keys)
    return cal_model, cal_base


def _score_fold(cfg: AppConfig, fitted: _Fitted, fit_s: pd.DataFrame, cal_s: pd.DataFrame) -> pd.DataFrame | None:
    """Guarded calibration scores for one (fit, calibration) fold."""
    def work() -> pd.DataFrame | None:
        return _calibration_scores(cfg, fitted, fit_s, cal_s)

    return guarded("calibration", work, None)


def fit_engine(
    cfg: AppConfig, labelled_static: pd.DataFrame, with_test: bool
) -> tuple[Engine, dict[str, pd.DataFrame]]:
    """Split labelled rows by time, fit, and calibrate. Returns the engine and the splits."""
    timer = Timer()
    lab = labelled_static.reset_index(drop=True)
    splits: dict[str, pd.DataFrame] = {}
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    mode = "split"
    try:
        if len(lab) < cfg.split.min_rows_for_holdout:
            raise SplitError(f"only {len(lab)} labelled rows (< split.min_rows_for_holdout)")
        if is_cross_sectional(lab, cfg):
            mode = "cross_sectional"
            sp = cross_sectional_split(lab["bond_id"], cfg.split, with_test=with_test)
        else:
            sp = time_split(lab["as_of"], lab["bond_id"], cfg.split, with_test=with_test)
        splits = {"train": lab.iloc[sp.train], "calib": lab.iloc[sp.calib], "test": lab.iloc[sp.test]}
        final_train = splits["train"]
        folds = [(splits["train"], splits["calib"])]
    except SplitError as exc:
        mode = "rolling_origin"
        log.warning("time split unavailable (%s); using rolling-origin calibration", exc)
        final_train = lab
        folds = [(lab.iloc[tr], lab.iloc[va])
                 for tr, va in rolling_origin_folds(lab["as_of"], cfg.split.rolling_folds)]
    fitted = _fit_components(cfg, final_train, timer)
    with timer.stage("calibrate"):
        parts = []
        for fit_s, cal_s in folds:
            f = fitted if mode != "rolling_origin" else _fit_components(cfg, fit_s, Timer())
            part = _score_fold(cfg, f, fit_s, cal_s)
            if part is not None:
                parts.append(part)
        scores = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        cal_model, cal_base = _calibrators(cfg, scores)
    with timer.stage("ood_fit"):
        ood: OODDetector | None = None
        if len(fitted.train_x):
            detector = OODDetector(cfg)
            ood = guarded("ood_fit", lambda: detector.fit(fitted.train_x), None)
    eng = Engine(cfg=cfg, fitted=fitted, ood=ood, cal_model=cal_model, cal_base=cal_base,
                 calibration_mode=mode, n_calibration=len(scores), feedback=scores, timer=timer)
    return eng, splits


def _price_bounds(x: pd.DataFrame, point_t: FloatArr, b: dict[float, tuple[FloatArr, FloatArr]],
                  cfg: AppConfig) -> tuple[FloatArr, dict[float, tuple[FloatArr, FloatArr]]]:
    """Target-space point/bounds -> price space (swapping ends for decreasing maps)."""
    point = to_price(x, point_t, cfg)
    out = {}
    for lv, (lo, hi) in b.items():
        p_lo, p_hi = to_price(x, lo, cfg), to_price(x, hi, cfg)
        out[lv] = (p_hi, p_lo) if is_decreasing(cfg) else (p_lo, p_hi)
    return point, out


Bounds = dict[float, tuple[FloatArr, FloatArr]]
BranchOut = tuple[FloatArr, Bounds, NDArray[np.bool_], NDArray[np.int64], NDArray[np.bool_]]


def _branch(x: pd.DataFrame, center: FloatArr, raw: Bounds, cals: Calibrators, scale: FloatArr,
            cfg: AppConfig, widen_f: FloatArr, alphas: dict[float, FloatArr]) -> BranchOut:
    """Conformalise one predictor (model or baseline) at per-row ACI alphas; to price space."""
    keys = segment_keys(x, cfg)
    ok = np.isfinite(center)
    depth = np.zeros(len(x), dtype=np.int64)
    inf = np.zeros(len(x), dtype=bool)
    bounds: dict[float, tuple[FloatArr, FloatArr]] = {}
    for lv in cfg.conformal.levels:
        lk = cals[lv].lookup(keys, alpha=alphas[lv])
        lo, hi = cqr_interval(raw[lv][0], raw[lv][1], lk.qhat, scale)
        lo, hi = widen(center, np.minimum(lo, center), np.maximum(hi, center), widen_f)
        bounds[lv] = (lo, hi)
        ok &= np.isfinite(lo) & np.isfinite(hi)
        depth = np.maximum(depth, lk.depth)
        inf |= lk.infinite
    point, pb = _price_bounds(x, center, bounds, cfg)
    for lo, hi in pb.values():
        ok &= np.isfinite(lo) & np.isfinite(hi)
    ok &= np.isfinite(point)
    return point, pb, ok, depth, inf


def predict_rows(eng: Engine, score_static: pd.DataFrame, history_static: pd.DataFrame,
                 extra_feedback: pd.DataFrame | None = None) -> pd.DataFrame:
    """Price ``score_static`` rows using labelled ``history_static`` as point-in-time context.

    ``extra_feedback`` adds dated conformity scores (e.g. earlier test rows in walk-forward
    evaluation) to the engine's calibration feedback for ACI; only dates strictly before each
    query's date are used.
    """
    cfg, timer = eng.cfg, eng.timer
    fb = eng.fitted.fb
    levels = cfg.conformal.levels
    with timer.stage("features_score"):
        hist = fb.build_history(history_static)
        x = fb.transform(score_static, hist).reset_index(drop=True)
    n = len(x)
    with timer.stage("aci"):
        feedback = eng.feedback
        if extra_feedback is not None and len(extra_feedback):
            feedback = pd.concat([feedback, extra_feedback], ignore_index=True)
        q_days = x["day"].to_numpy(np.int64)
        m_paths = aci_paths(cfg, eng.cal_model, feedback, "m_")
        b_paths = aci_paths(cfg, eng.cal_base, feedback, "b_")
        m_alpha = {lv: p.at(q_days) for lv, p in m_paths.items()}
        b_alpha = {lv: p.at(q_days) for lv, p in b_paths.items()}
        eng.final_alpha = {level_label(lv): p.final for lv, p in m_paths.items()}
    usable = (x["priceable"] & x["has_history"]).to_numpy()
    with timer.stage("ood"):
        if eng.ood is not None and n:
            ood_flag, ood_reason = guarded("ood", lambda: eng.ood.flags(x), (np.ones(n, bool), ["ood_failed"] * n))  # type: ignore[union-attr]
        else:
            ood_flag, ood_reason = np.ones(n, bool), ["no_ood_model"] * n
    widen_f = np.where(ood_flag, cfg.uncertainty.ood_widen_factor, 1.0)
    scale = evidence_scale(x, cfg)

    with timer.stage("predict_model"):
        model = eng.fitted.model
        qp = guarded("predict_model", lambda: model_quantiles(model, x, cfg), None)
        if qp is not None and model is not None:
            qs = model.quantiles
            m_center = np.where(usable, qp[:, _q_index(qs, 0.5)], np.nan)
            m_raw = {lv: _level_bounds(qp, qs, lv) for lv in levels}
        else:
            m_center = np.full(n, np.nan)
            m_raw = {lv: (np.full(n, np.nan), np.full(n, np.nan)) for lv in levels}
        m_point, m_b, m_ok, m_depth, m_inf = _branch(
            x, m_center, m_raw, eng.cal_model, scale, cfg, widen_f, m_alpha)
    with timer.stage("predict_baseline"):
        b_center = np.where(usable, baseline_target(x, cfg), np.nan)
        b_raw = {lv: (b_center, b_center) for lv in levels}
        b_point, b_b, b_ok, b_depth, b_inf = _branch(
            x, b_center, b_raw, eng.cal_base, scale, cfg, widen_f, b_alpha)
    with timer.stage("fallback"):
        y_hist = hist.frame["yield"].to_numpy(np.float64)
        center = float(np.nanmedian(y_hist)) if np.isfinite(y_hist).any() else None
        f_point, f_b = fallback_prices(x, center, cfg)

    use_m = usable & m_ok
    use_b = usable & ~use_m & b_ok
    method = np.where(use_m, "model", np.where(use_b, "baseline", "fallback"))
    point = np.where(use_m, m_point, np.where(use_b, b_point, f_point))
    bounds = {
        lv: (np.where(use_m, m_b[lv][0], np.where(use_b, b_b[lv][0], f_b[lv][0])),
             np.where(use_m, m_b[lv][1], np.where(use_b, b_b[lv][1], f_b[lv][1])))
        for lv in levels
    }
    bounds = nest(point, bounds)
    floor = cfg.pricing.min_price
    point = np.maximum(point, floor)
    bounds = {lv: (np.maximum(lo, floor), np.maximum(hi, floor)) for lv, (lo, hi) in bounds.items()}

    depth = np.where(use_m, m_depth, b_depth)
    inf = np.where(use_m, m_inf, b_inf)
    medium = (x["comp_level"].fillna(math.inf).to_numpy() >= cfg.uncertainty.medium_if_comparable_level_at_least) \
        | (depth > 0) | (method == "baseline")
    low = ood_flag | (method == "fallback") | inf
    flag = np.where(low, "low", np.where(medium, "medium", "high"))

    out = pd.DataFrame({"_row": x["_row"].to_numpy(), "bond_id": x["bond_id"].to_numpy(), "point": point})
    for lv in levels:
        out[f"lo_{level_label(lv)}"] = bounds[lv][0]
        out[f"hi_{level_label(lv)}"] = bounds[lv][1]
    out["confidence_flag"] = flag
    out["method"] = method
    # diagnostics (not part of the submission CSV)
    out["baseline_point"] = np.where(b_ok & usable, b_point, np.nan)
    for lv in levels:
        out[f"b_lo_{level_label(lv)}"] = np.where(b_ok & usable, b_b[lv][0], np.nan)
        out[f"b_hi_{level_label(lv)}"] = np.where(b_ok & usable, b_b[lv][1], np.nan)
    out["ood_reason"] = ood_reason
    out["comp_count"] = x["comp_count"].to_numpy()
    out["comp_level"] = x["comp_level"].to_numpy()
    out["segment_depth"] = depth
    out["rating_bucket"] = x["rating_bucket"].to_numpy()
    out["tenor_bucket"] = x["tenor_bucket"].to_numpy()
    out["staleness_days"] = x["staleness_days"].to_numpy()
    out["coupon"] = x["coupon"].to_numpy()
    out["tenor_years"] = x["tenor_years"].to_numpy()
    # Duration-free width: the 90%-or-nearest interval expressed in yield basis points.
    lv_w = min(levels, key=lambda lv: abs(lv - 0.9))
    y_lo = yield_from_price(bounds[lv_w][1], x["coupon"], x["tenor_years"], cfg.pricing)
    y_hi = yield_from_price(bounds[lv_w][0], x["coupon"], x["tenor_years"], cfg.pricing)
    out["width_bp"] = (y_hi - y_lo) * 1e4
    return out.sort_values("_row", kind="mergesort").reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------------------------
@dataclass
class RunResult:
    """Predictions (+ truth when evaluating) and run metadata."""

    predictions: pd.DataFrame
    truth: FloatArr | None
    engine: Engine | None
    note: str
    splits: dict[str, pd.DataFrame] = field(default_factory=dict)


def evaluate(cfg: AppConfig, static: pd.DataFrame) -> RunResult:
    """Held-out walk-forward evaluation on the newest labelled slice.

    The model never trains on test rows. A test row dated ``t`` may use labels of other bonds
    dated ``<= t`` and, for ACI, realised misses dated strictly before ``t``.
    """
    lab = static[static["label_valid"] & static["priceable"]].reset_index(drop=True)
    if len(lab) < cfg.split.min_rows_for_holdout:
        return RunResult(pd.DataFrame(), None, None,
                         f"held-out evaluation skipped: {len(lab)} labelled rows < split.min_rows_for_holdout")
    try:
        eng, sp = fit_engine(cfg, lab, with_test=True)
    except SplitError as exc:
        return RunResult(pd.DataFrame(), None, None, f"held-out evaluation skipped: {exc}")
    if not sp:
        return RunResult(pd.DataFrame(), None, eng, "held-out evaluation skipped: rolling-origin mode")
    # Walk-forward: each test row's comparables use labels dated <= its own date of OTHER bonds
    # (never its own label); the model was fitted on the train slice only.
    known = pd.concat([sp["train"], sp["calib"], sp["test"]])
    test = sp["test"].sort_values("_row", kind="mergesort")
    feedback = None
    if cfg.conformal.aci_gamma > 0:  # realised test misses feed ACI for *later* test dates only
        before = pd.concat([sp["train"], sp["calib"]])

        def score_test() -> pd.DataFrame | None:
            return _calibration_scores(cfg, eng.fitted, before, test)

        feedback = guarded("test_feedback", score_test, None)
    preds = predict_rows(eng, test, known, extra_feedback=feedback)
    truth = test.set_index("_row").loc[preds["_row"], "price"].to_numpy(np.float64)
    where = "held-out bonds (cross-sectional split)" if eng.calibration_mode == "cross_sectional" \
        else "newest labelled rows"
    return RunResult(preds, truth, eng, f"evaluated on {len(test)} {where}", sp)


def predict(cfg: AppConfig, static: pd.DataFrame) -> RunResult:
    """Train on labelled rows, calibrate on the most recent slice, price unlabelled rows."""
    lab = static[static["label_valid"] & static["priceable"]].reset_index(drop=True)
    score = static[~(static["label_valid"] & static["priceable"])]
    if len(score) == 0:
        return RunResult(pd.DataFrame(), None, None, "no unlabelled rows to price")
    def fit() -> Engine | None:
        return fit_engine(cfg, lab, with_test=False)[0]

    eng = guarded("fit_engine", fit, None) if len(lab) else None
    if eng is None:
        eng = _empty_engine(cfg, static)
    preds = predict_rows(eng, score, lab)
    return RunResult(preds, None, eng, f"priced {len(preds)} rows using {len(lab)} labelled rows")


def _empty_engine(cfg: AppConfig, static: pd.DataFrame) -> Engine:
    """An engine with no model and no calibration: every row goes to fallback."""
    fb = FeatureBuilder(cfg).fit(static)
    keys = [np.array([], dtype=str)] * len(cfg.conformal.segment_levels)
    cals = {lv: MondrianCalibrator(cfg.conformal, 1 - lv).fit(np.array([]), keys) for lv in cfg.conformal.levels}
    return Engine(cfg=cfg, fitted=_Fitted(fb=fb, model=None, train_x=pd.DataFrame()), ood=None,
                  cal_model=cals, cal_base=dict(cals), calibration_mode="none", n_calibration=0)
