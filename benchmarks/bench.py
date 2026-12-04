"""Benchmarks (NOT part of `make run`). All data here is SYNTHETIC.

Sections (all written to ``<out>/bench.json``; cProfile listing to ``<out>/profile.txt``):
1. multi_seed   - 10 independently generated datasets: coverage / width / MAE, mean +/- std.
2. shift        - regime shift in the newest period: plain CQR vs ``shift_inflation`` vs ACI.
3. latency      - batch latency p50/p99 and throughput (bonds/sec) of the fitted engine.
4. stress_10x   - end-to-end run on 10x the sample size.
5. profile      - comparables: reference loop vs vectorised (before/after), plus cProfile.
6. hidden_truth - predict-mode output on the shipped sample scored against its hidden truth.

Usage: python -m benchmarks.bench --out outputs/bench [--quick]
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import AppConfig, level_label, load_config
from src.data.sample import SAMPLE_NAME, TRUTH_NAME
from src.data.schema import validate_frame
from src.data.synthetic import generate
from src.evaluation.metrics import coverage, interval_report
from src.features.builders import FeatureBuilder
from src.features.comparables import pit_group_stats
from src.io.writer import write_json
from src.pipeline import evaluate, fit_engine, predict_rows
from src.runner import baseline_view, run

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "default.yaml"


def _static(cfg: AppConfig, df: pd.DataFrame) -> pd.DataFrame:
    return FeatureBuilder(cfg).static(validate_frame(df, cfg).df)


def _summ(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def _eval_once(cfg: AppConfig, seed: int, shift: bool) -> dict[str, Any]:
    df = generate(cfg, seed=seed, regime_shift=shift, n_unlabelled=0).frame
    res = evaluate(cfg, _static(cfg, df))
    assert res.truth is not None
    rep = interval_report(res.truth, res.predictions, cfg)
    b = baseline_view(res.predictions)
    ok = np.isfinite(b["point"].to_numpy(np.float64))
    brep = interval_report(res.truth[ok], b[ok].reset_index(drop=True), cfg)
    return {"model": rep, "baseline": brep}


def multi_seed(cfg: AppConfig, seeds: list[int]) -> dict[str, Any]:
    """Robustness over independently generated datasets (default config, no shift)."""
    runs = [_eval_once(cfg, s, shift=False) for s in seeds]
    out: dict[str, Any] = {"seeds": seeds, "levels": {}}
    for lv in cfg.conformal.levels:
        lab = level_label(lv)
        out["levels"][lab] = {
            "coverage": _summ([r["model"]["levels"][lab]["coverage"] for r in runs]),
            "mean_width": _summ([r["model"]["levels"][lab]["mean_width"] for r in runs]),
            "winkler": _summ([r["model"]["levels"][lab]["winkler"] for r in runs]),
            "baseline_coverage": _summ([r["baseline"]["levels"][lab]["coverage"] for r in runs]),
            "baseline_mean_width": _summ([r["baseline"]["levels"][lab]["mean_width"] for r in runs]),
        }
    for k in ("mae", "mean_pinball", "crps_approx"):
        out[k] = {"model": _summ([r["model"][k] for r in runs]), "baseline": _summ([r["baseline"][k] for r in runs])}
    return out


SHIFT_VARIANTS: list[tuple[str, bool, dict[str, object]]] = [
    ("stable / plain CQR", False, {"conformal.aci_gamma": 0.0}),
    ("stable / ACI (default)", False, {}),
    ("shift / plain CQR", True, {"conformal.aci_gamma": 0.0}),
    ("shift / plain CQR + shift_inflation 1.3", True, {"conformal.aci_gamma": 0.0, "conformal.shift_inflation": 1.3}),
    ("shift / ACI (default)", True, {}),
]


def shift_experiment(seeds: list[int]) -> dict[str, Any]:
    """Regime shift (spread level up, noise x1.6 in the newest 20%) vs calibration strategy."""
    out: dict[str, Any] = {}
    for name, shift, overrides in SHIFT_VARIANTS:
        cfg = load_config(CONFIG, overrides)
        runs = [_eval_once(cfg, s, shift=shift) for s in seeds]
        out[name] = {
            level_label(lv): {
                "coverage": _summ([r["model"]["levels"][level_label(lv)]["coverage"] for r in runs]),
                "mean_width": _summ([r["model"]["levels"][level_label(lv)]["mean_width"] for r in runs]),
                "winkler": _summ([r["model"]["levels"][level_label(lv)]["winkler"] for r in runs]),
            } for lv in cfg.conformal.levels
        }
    return out


def latency(cfg: AppConfig, reps: int) -> dict[str, Any]:
    """Batch latency of pricing with an already fitted engine, at several batch sizes."""
    df = generate(cfg, n_unlabelled=0).frame
    st = _static(cfg, df)
    lab = st[st["label_valid"] & st["priceable"]].reset_index(drop=True)
    eng, _ = fit_engine(cfg, lab, with_test=False)
    recent = lab.tail(len(lab) // 4)
    out: dict[str, Any] = {}
    for bs in (1, 100, 1000):
        rng = np.random.default_rng(0)
        times = []
        for _ in range(reps):
            batch = recent.iloc[np.sort(rng.choice(len(recent), size=min(bs, len(recent)), replace=False))]
            t0 = time.perf_counter()
            predict_rows(eng, batch, lab)
            times.append(time.perf_counter() - t0)
        t = np.asarray(times)
        out[f"batch_{bs}"] = {"p50_s": float(np.percentile(t, 50)), "p99_s": float(np.percentile(t, 99)),
                              "throughput_bonds_per_s": float(bs / np.median(t))}
    return out


def stress(cfg: AppConfig, factor: int) -> dict[str, Any]:
    """End-to-end run on ``factor`` x the default sample size."""
    n = cfg.synthetic.n_bonds * factor
    data = generate(cfg, n_bonds=n, n_unlabelled=cfg.synthetic.n_unlabelled * factor)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "big.csv"
        data.frame.to_csv(p, index=False)
        t0 = time.perf_counter()
        m = run(cfg, p, Path(tmp) / "out", "both")
        total = time.perf_counter() - t0
    return {"rows": n, "seconds": total, "rows_per_s": n / total, "timings": m["timings_seconds"]}


def profile_comparables(cfg: AppConfig) -> dict[str, Any]:
    """Before/after timing of the point-in-time comparables (loop vs vectorised)."""
    df = generate(cfg, n_unlabelled=0).frame
    fb = FeatureBuilder(cfg)
    st = fb.static(validate_frame(df, cfg).df)
    fb.fit(st)
    hist = fb.build_history(st).frame
    keys = hist[["rating_bucket", "tenor_bucket", "sector"]].astype(str).agg("|".join, axis=1).to_numpy(str)
    days, vals = hist["day"].to_numpy(np.int64), hist["spread"].to_numpy(np.float64)
    out = {}
    for method in ("loop", "vectorized"):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            pit_group_stats(keys, days, vals, keys, days, cfg.features.max_comparables,
                            cfg.features.recency_halflife_days, method=method)
            ts.append(time.perf_counter() - t0)
        out[method] = min(ts)
    out["speedup"] = out["loop"] / out["vectorized"]
    out["rows"] = len(hist)
    return out


def cprofile_run(cfg: AppConfig, out_dir: Path) -> list[str]:
    """cProfile one full `make run`-equivalent; returns the top cumulative entries."""
    pr = cProfile.Profile()
    with tempfile.TemporaryDirectory() as tmp:
        pr.enable()
        run(cfg, ROOT / "data" / "sample" / SAMPLE_NAME, Path(tmp), "both")
        pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(15)
    (out_dir / "profile.txt").write_text(s.getvalue(), encoding="utf-8")
    return [ln.strip() for ln in s.getvalue().splitlines() if "{" in ln or ".py:" in ln][:15]


def hidden_truth(cfg: AppConfig) -> dict[str, Any]:
    """Score predict-mode prices for the sample's unlabelled bonds against hidden truth."""
    with tempfile.TemporaryDirectory() as tmp:
        run(cfg, ROOT / "data" / "sample" / SAMPLE_NAME, Path(tmp), "predict")
        p = pd.read_csv(Path(tmp) / "predictions.csv")
    truth = pd.read_csv(ROOT / "data" / "sample" / TRUTH_NAME)
    m = p.merge(truth[["bond_id", "true_price"]], on="bond_id", how="left")
    y = m["true_price"].to_numpy(np.float64)
    out: dict[str, Any] = {"n": len(m), "mae": float(np.mean(np.abs(y - m["point"])))}
    for lv in cfg.conformal.levels:
        lab = level_label(lv)
        out[f"coverage_{lab}"] = coverage(y, m[f"lo_{lab}"].to_numpy(), m[f"hi_{lab}"].to_numpy())
        out[f"mean_width_{lab}"] = float((m[f"hi_{lab}"] - m[f"lo_{lab}"]).mean())
    out["by_flag"] = {
        str(f): {"n": len(g), "coverage_90": coverage(g["true_price"].to_numpy(), g["lo_90"].to_numpy(),
                                                      g["hi_90"].to_numpy()),
                 "mean_width_90": float((g["hi_90"] - g["lo_90"]).mean())}
        for f, g in sorted(m.groupby("confidence_flag"))
    }
    return out


def main() -> None:
    """Run every benchmark section and write bench.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/bench")
    ap.add_argument("--quick", action="store_true", help="fewer seeds/reps (smoke test)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)
    n_seeds = 3 if args.quick else 10
    res: dict[str, Any] = {"note": "all benchmark data is SYNTHETIC"}
    sections = [
        ("profile_comparables", lambda: profile_comparables(cfg)),
        ("hidden_truth", lambda: hidden_truth(cfg)),
        ("multi_seed", lambda: multi_seed(cfg, list(range(100, 100 + n_seeds)))),
        ("shift", lambda: shift_experiment(list(range(200, 200 + (2 if args.quick else 5))))),
        ("latency", lambda: latency(cfg, 5 if args.quick else 30)),
        ("stress_10x", lambda: stress(cfg, 2 if args.quick else 10)),
        ("cprofile_top", lambda: cprofile_run(cfg, out)),
    ]
    for name, fn in sections:
        t0 = time.perf_counter()
        res[name] = fn()
        print(f"[bench] {name} done in {time.perf_counter() - t0:.1f}s", flush=True)
        write_json(res, out / "bench.json")
    print(f"[bench] wrote {out / 'bench.json'}")


if __name__ == "__main__":
    main()
