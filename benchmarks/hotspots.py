"""Before/after timings of the profiled hot spots (reproducible; NOT part of `make run`).

Each "before" implementation is the original code path kept verbatim as a reference; each
"after" is the production code. Every pair is asserted to give identical results before
timing. Data: SYNTHETIC, 10x the default sample size.

Usage: python -m benchmarks.hotspots [--factor 10] [--out outputs/bench/hotspots.json]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import AppConfig, load_config
from src.data.schema import normalize_rating, validate_frame
from src.data.synthetic import generate
from src.features.builders import FeatureBuilder, concat_keys
from src.features.comparables import PitStats, _vectorized_impl, pit_group_stats
from src.io.writer import write_json
from src.pricing import price_from_yield, price_from_yield_cashflows, yield_from_price
from src.uncertainty.ood import reason_text

ROOT = Path(__file__).resolve().parents[1]


def _best(fn: Callable[[], Any], reps: int = 3) -> tuple[float, Any]:
    best, out = np.inf, None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


# ----------------------------------------------------------------- "before" references
def yield_before(price: np.ndarray, c: np.ndarray, t: np.ndarray, cfg: AppConfig) -> np.ndarray:
    """Bisection on the explicit cash-flow price (original implementation)."""
    p = cfg.pricing
    lo, hi = np.full_like(price, p.yield_bounds[0]), np.full_like(price, p.yield_bounds[1])
    for _ in range(p.solver_iterations):
        mid = 0.5 * (lo + hi)
        up = price_from_yield_cashflows(mid, c, t, p) > price
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def keys_before(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Row-wise ``agg('|'.join)`` (original implementation)."""
    return df[cols].astype(str).agg("|".join, axis=1).to_numpy(dtype=str)


def pit_before(hk: np.ndarray, hd: np.ndarray, hv: np.ndarray, qk: np.ndarray, qd: np.ndarray,
               window: int, halflife: float) -> PitStats:
    """One boolean mask per group over all queries (original implementation)."""
    count = np.zeros(len(qk), dtype=np.int64)
    med = np.full(len(qk), np.nan)
    finite = np.isfinite(hv)
    hk, hd, hv = hk[finite], hd[finite], hv[finite]
    order = np.lexsort((hd, hk))
    hk, hd, hv = hk[order], hd[order], hv[order]
    for key in sorted(set(qk.tolist())):
        qm = qk == key
        lo, hi = np.searchsorted(hk, key, "left"), np.searchsorted(hk, key, "right")
        if hi == lo:
            continue
        st = _vectorized_impl(hd[lo:hi], hv[lo:hi], qd[qm], np.full(int(qm.sum()), -1, dtype=np.int64),
                              window, halflife, False)
        count[qm], med[qm] = st.count, st.median
    return PitStats(count=count, median=med)


def rating_before(s: pd.Series, scale: list[str]) -> list[str | None]:
    """Regex normalisation on every row (original implementation)."""
    return [normalize_rating(v, scale) for v in s]


def rating_after(s: pd.Series, scale: list[str]) -> list[str | None]:
    """Normalise each distinct string once (production approach in schema.validate_frame)."""
    vals = s.fillna("").astype(str)
    cache = {v: normalize_rating(v, scale) for v in pd.unique(vals)}
    return [cache[v] for v in vals]


def ood_text_before(mat: np.ndarray, names: list[str]) -> list[str]:
    """Reason string assembled per row (original implementation)."""
    return [";".join(k for k, on in zip(names, mat[i], strict=True) if on) for i in range(len(mat))]




# ----------------------------------------------------------------- driver
def main() -> None:
    """Time every before/after pair and write the results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=int, default=10)
    ap.add_argument("--out", default="outputs/bench/hotspots.json")
    args = ap.parse_args()
    cfg = load_config(ROOT / "config" / "default.yaml")
    n = cfg.synthetic.n_bonds * args.factor
    raw = generate(cfg, n_bonds=n, n_unlabelled=0).frame
    fb = FeatureBuilder(cfg)
    st = fb.static(validate_frame(raw, cfg).df)
    fb.fit(st)
    x = fb.impute_frame(st)
    res: dict[str, Any] = {"rows": n, "note": "SYNTHETIC data; best of 3 runs; seconds"}

    price, c, t = x["price"].to_numpy(), x["coupon"].to_numpy(), x["tenor_years"].to_numpy()
    assert np.allclose(price_from_yield(0.07, c, t, cfg.pricing),
                       price_from_yield_cashflows(0.07, c, t, cfg.pricing), rtol=1e-12, atol=1e-10)
    tb, yb = _best(lambda: yield_before(price, c, t, cfg), reps=1)
    ta, ya = _best(lambda: yield_from_price(price, c, t, cfg.pricing))
    assert np.allclose(ya, yb, atol=1e-9)
    res["yield_solver"] = {"before": tb, "after": ta, "speedup": tb / ta}

    cols = ["rating_bucket", "tenor_bucket", "sector"]
    tb, kb = _best(lambda: keys_before(x, cols))
    ta, ka = _best(lambda: concat_keys(x, cols))
    assert np.array_equal(kb, ka)
    res["group_keys"] = {"before": tb, "after": ta, "speedup": tb / ta}

    hist = fb.build_history(st).frame
    hk, hd, hv = concat_keys(hist, cols), hist["day"].to_numpy(np.int64), hist["spread"].to_numpy()
    f = cfg.features
    tb, pb = _best(lambda: pit_before(hk, hd, hv, hk, hd, f.max_comparables, f.recency_halflife_days))
    ta, pa = _best(lambda: pit_group_stats(hk, hd, hv, hk, hd, f.max_comparables, f.recency_halflife_days))
    assert np.array_equal(pb.count, pa.count) and np.allclose(pb.median, pa.median, equal_nan=True)
    res["comparables_grouping"] = {"before": tb, "after": ta, "speedup": tb / ta}

    scale = cfg.data.rating_scale
    tb, rb = _best(lambda: rating_before(raw[cfg.data.rating_col], scale))
    ta, ra = _best(lambda: rating_after(raw[cfg.data.rating_col], scale))
    assert rb == ra
    res["rating_normalisation"] = {"before": tb, "after": ta, "speedup": tb / ta}

    rng = np.random.default_rng(0)
    names = [f"reason_{i}" for i in range(14)]
    mat = rng.random((n, len(names))) < 0.03
    tb, ob = _best(lambda: ood_text_before(mat, names))
    ta, oa = _best(lambda: reason_text(mat, names))
    assert ob == oa
    res["ood_reason_text"] = {"before": tb, "after": ta, "speedup": tb / ta}

    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:22s} before={v['before']:.3f}s after={v['after']:.3f}s speedup={v['speedup']:.1f}x")
    write_json(res, args.out)


if __name__ == "__main__":
    main()
