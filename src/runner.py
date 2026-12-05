"""Top-level run: load -> (evaluate) -> (predict) -> write outputs + metrics + plot."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.data.loader import load
from src.evaluation.breakdown import (
    bootstrap_report,
    coverage_by_period,
    coverage_by_staleness,
    last_trade_report,
    pit_bins,
    yield_errors_bp,
)
from src.evaluation.calibration import binomial_halfwidth, coverage_by_group, reliability
from src.evaluation.metrics import interval_report, segment_coverage
from src.evaluation.plots import calibration_plot
from src.evaluation.stress import rate_shock
from src.features.builders import FeatureBuilder
from src.io.writer import output_columns, write_json, write_predictions
from src.pipeline import RunResult, evaluate, predict

log = logging.getLogger(__name__)


def baseline_view(preds: pd.DataFrame) -> pd.DataFrame:
    """Rows where the baseline produced a value, renamed to the standard column names."""
    cols = {c: c[2:] for c in preds.columns if c.startswith("b_")}
    cols["baseline_point"] = "point"
    view = preds[list(cols)].rename(columns=cols)
    keep = ["rating_bucket", "tenor_bucket", "comp_count", "coupon", "tenor_years"]
    return pd.concat([view, preds[keep]], axis=1)


def _counts(df: pd.DataFrame, col: str) -> dict[str, int]:
    """Sorted value counts of a column ({} for an empty frame)."""
    return {str(k): int(v) for k, v in sorted(df[col].value_counts().items())} if len(df) else {}


def evaluation_metrics(res: RunResult, cfg: AppConfig) -> dict[str, object]:
    """All held-out metrics: model vs baseline, segments, groups, binomial bands."""
    assert res.truth is not None
    y, p = res.truth, res.predictions
    out: dict[str, object] = {"note": res.note, "model": interval_report(y, p, cfg)}
    b = baseline_view(p)
    has_b = np.isfinite(b["point"].to_numpy(np.float64))
    if has_b.any():
        out["baseline"] = interval_report(y[has_b], b[has_b].reset_index(drop=True), cfg)
        out["model_on_baseline_rows"] = interval_report(y[has_b], p[has_b].reset_index(drop=True), cfg)
    out["segments"] = segment_coverage(y, p, cfg)
    out["by_confidence_flag"] = coverage_by_group(y, p, "confidence_flag", cfg)
    out["by_method"] = coverage_by_group(y, p, "method", cfg)
    out["binomial_3se_halfwidth"] = {f"{lv:g}": binomial_halfwidth(lv, len(y)) for lv in cfg.conformal.levels}
    err_bp = {"model": yield_errors_bp(y, p, cfg)}
    if has_b.any():
        err_bp["baseline"] = yield_errors_bp(y[has_b], b[has_b].reset_index(drop=True), cfg)
    out["error_bp"] = err_bp
    out["by_staleness"] = coverage_by_staleness(y, p, cfg)
    out["by_period"] = coverage_by_period(y, p, cfg)
    out["bootstrap"] = bootstrap_report(y, p, b["point"].to_numpy(np.float64), cfg)
    out["pit_bins"] = pit_bins(y, p, cfg)
    out["last_trade"] = last_trade_report(y, p, cfg)
    if res.engine is not None:
        out["calibration_mode"] = res.engine.calibration_mode
        out["n_calibration"] = res.engine.n_calibration
        out["aci_gamma"] = cfg.conformal.aci_gamma
        out["aci_final_alpha"] = res.engine.final_alpha
    return out


def to_input_units(df: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Divide every price column by the input price scale (no-op when scale == 1)."""
    if scale == 1.0 or not len(df):
        return df
    named = ("point", "baseline_point", "true_price", "model_point", "own_last_price")
    price_cols = [c for c in df.columns if c in named or c.startswith(("lo_", "hi_", "b_lo_", "b_hi_"))]
    return df.assign(**{c: df[c] / scale for c in price_cols})


def run(cfg: AppConfig, input_path: str | Path, out_dir: str | Path, mode: str = "both") -> dict[str, object]:
    """Execute a run and write every artefact into ``out_dir``. Returns the metrics dict."""
    t_start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    clean = load(input_path, cfg)
    for w in clean.warnings:
        log.warning(w)
    static = FeatureBuilder(cfg).static(clean.df)
    scale = clean.report.price_scale  # metrics stay in "per face_value" units; CSVs use input units
    timings: dict[str, float] = {"load_validate": time.perf_counter() - t0}
    metrics: dict[str, object] = {"input": clean.report.model_dump(), "config_seed": cfg.seed,
                                  "target_space": cfg.model.target_space}

    if mode in ("evaluate", "both"):
        t0 = time.perf_counter()
        ev = evaluate(cfg, static)
        timings["evaluate_total"] = time.perf_counter() - t0
        if ev.truth is not None and len(ev.predictions):
            metrics["evaluation"] = evaluation_metrics(ev, cfg)
            assert ev.engine is not None
            timings.update({f"evaluate.{k}": v for k, v in sorted(ev.engine.timer.seconds.items())})
            write_predictions(to_input_units(ev.predictions, scale), out / "eval_predictions.csv", cfg)
            to_input_units(ev.predictions.assign(true_price=ev.truth), scale).to_csv(
                out / "eval_diagnostics.csv", index=False, float_format="%.6f", lineterminator="\n")
            bview = baseline_view(ev.predictions)
            ok = np.isfinite(bview["point"].to_numpy(np.float64))
            calibration_plot(
                reliability(ev.truth, ev.predictions, cfg),
                reliability(ev.truth[ok], bview[ok], cfg) if ok.any() else None,
                len(ev.truth), ev.predictions, out / "calibration.png",
                f"Held-out calibration (n={len(ev.truth)})", pit_bins(ev.truth, ev.predictions, cfg),
            )
        else:
            metrics["evaluation"] = {"note": ev.note}

    if mode in ("predict", "both"):
        t0 = time.perf_counter()
        pr = predict(cfg, static)
        timings["predict_total"] = time.perf_counter() - t0
        if pr.engine is not None:
            timings.update({f"predict.{k}": v for k, v in sorted(pr.engine.timer.seconds.items())})
        preds = pr.predictions if len(pr.predictions) else pd.DataFrame(columns=output_columns(cfg))
        write_predictions(to_input_units(preds, scale), out / "predictions.csv", cfg)
        if len(pr.predictions):
            to_input_units(pr.predictions, scale).to_csv(
                out / "diagnostics.csv", index=False, float_format="%.6f", lineterminator="\n")
        metrics["prediction"] = {
            "note": pr.note,
            "aci_final_alpha": pr.engine.final_alpha if pr.engine is not None else {},
            "n_rows": int(len(pr.predictions)),
            "method_counts": _counts(preds, "method"),
            "flag_counts": _counts(preds, "confidence_flag"),
        }
        if len(pr.predictions):
            metrics["stress"] = rate_shock(pr.predictions, cfg)
    total = time.perf_counter() - t_start
    timings["total"] = total
    metrics["timings_seconds"] = timings
    metrics["throughput_rows_per_sec"] = (clean.report.n_rows / total) if total > 0 else None
    write_json(metrics, out / "metrics.json")
    return metrics
