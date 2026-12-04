"""Reproduces the two design choices made on VALIDATION seeds (never the test slice/sample).

1. ``model.residual_over_baseline``: direct spread vs residual-over-matrix target, seeds 300-304.
2. ``conformal.aci_gamma``: grid over a stable regime (seeds 300-304) and a regime shift
   (seeds 310-314); the chosen value minimises the mean 90% interval (Winkler) score over both.

Seeds 100-109 (multi-seed bench), 200-204 (shift bench) and 42 (sample) are kept out.
Usage: python -m benchmarks.model_selection [--out benchmarks/results/model_selection.json]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.bench import CONFIG, _eval_once
from src.config import load_config
from src.io.writer import write_json

STABLE, SHIFTED = list(range(300, 305)), list(range(310, 315))
GAMMAS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]


def _mean(runs: list[dict[str, Any]], who: str, *path: str) -> float:
    vals = []
    for r in runs:
        node: Any = r[who]
        for p in path:
            node = node[p]
        vals.append(float(node))
    return float(np.mean(vals))


def select_target() -> dict[str, Any]:
    """Direct vs residual target on stable validation seeds."""
    out: dict[str, Any] = {}
    for resid in (False, True):
        cfg = load_config(CONFIG, {"model.residual_over_baseline": resid})
        runs = [_eval_once(cfg, s, shift=False) for s in STABLE]
        out[f"residual={resid}"] = {
            "mae": _mean(runs, "model", "mae"), "mean_pinball": _mean(runs, "model", "mean_pinball"),
            "baseline_mae": _mean(runs, "baseline", "mae"),
            "coverage_90": _mean(runs, "model", "levels", "90", "coverage"),
            "width_90": _mean(runs, "model", "levels", "90", "mean_width"),
        }
    return out


def select_gamma() -> dict[str, Any]:
    """ACI step size by mean 90% Winkler score over stable + shifted validation regimes."""
    out: dict[str, Any] = {}
    for g in GAMMAS:
        cfg = load_config(CONFIG, {"conformal.aci_gamma": g})
        rec: dict[str, Any] = {}
        for name, seeds, shift in (("stable", STABLE, False), ("shift", SHIFTED, True)):
            runs = [_eval_once(cfg, s, shift=shift) for s in seeds]
            rec[name] = {lab: {"coverage": _mean(runs, "model", "levels", lab, "coverage"),
                               "width": _mean(runs, "model", "levels", lab, "mean_width"),
                               "winkler": _mean(runs, "model", "levels", lab, "winkler")}
                         for lab in ("50", "80", "90", "95")}
        rec["winkler90_mean_over_regimes"] = 0.5 * (rec["stable"]["90"]["winkler"] + rec["shift"]["90"]["winkler"])
        out[f"{g:g}"] = rec
        print(f"gamma={g:g}: W90 mean={rec['winkler90_mean_over_regimes']:.3f} "
              f"cov90 stable={rec['stable']['90']['coverage']:.3f} shift={rec['shift']['90']['coverage']:.3f}",
              flush=True)
    best = min(out, key=lambda k: out[k]["winkler90_mean_over_regimes"])
    return {"grid": out, "selected": best}


def main() -> None:
    """Run both selections and write the evidence file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/model_selection.json")
    args = ap.parse_args()
    res = {"note": "SYNTHETIC validation seeds only", "target": select_target()}
    print("target:", {k: round(v["mae"], 3) for k, v in res["target"].items()}, flush=True)
    res["aci_gamma"] = select_gamma()
    print("selected aci_gamma:", res["aci_gamma"]["selected"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json(res, args.out)


if __name__ == "__main__":
    main()
