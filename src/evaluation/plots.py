"""Calibration plot (matplotlib, Agg backend: no display needed)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.calibration import binomial_halfwidth


def calibration_plot(
    model_pairs: list[tuple[float, float]],
    baseline_pairs: list[tuple[float, float]] | None,
    n: int,
    preds: pd.DataFrame,
    path: str | Path,
    title: str,
) -> None:
    """Reliability diagram (nominal vs empirical) and interval width vs comparables count."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    nom = np.array([p for p, _ in model_pairs])
    grid = np.linspace(min(nom.min(), 0.4), 1.0, 50)
    band = np.array([binomial_halfwidth(g, n) for g in grid])
    ax1.fill_between(grid, grid - band, grid + band, color="0.85", label="±3 s.e. (binomial)")
    ax1.plot(grid, grid, color="0.4", lw=1, ls="--", label="ideal")
    ax1.plot(nom, [e for _, e in model_pairs], "o-", color="#2a6fdb", label="model + CQR")
    if baseline_pairs:
        ax1.plot(nom, [e for _, e in baseline_pairs], "s--", color="#d9822b", label="matrix baseline + CP")
    ax1.set(xlabel="nominal coverage", ylabel="empirical coverage", title=title)
    ax1.legend(fontsize=8, loc="upper left")
    if len(preds) and {"comp_count", "width_bp"} <= set(preds.columns):
        c = preds["comp_count"].to_numpy(np.float64)
        w = preds["width_bp"].to_numpy(np.float64)
        ok = np.isfinite(c) & np.isfinite(w)
        ax2.scatter(c[ok], w[ok], s=6, alpha=0.3, color="#2a6fdb", label="bond")
        edges = np.unique(np.quantile(c[ok], np.linspace(0, 1, 7))) if ok.any() else np.array([])
        if len(edges) > 2:
            idx = np.clip(np.digitize(c[ok], edges[1:-1]), 0, len(edges) - 2)
            mids = [np.median(c[ok][idx == i]) for i in range(len(edges) - 1) if (idx == i).any()]
            meds = [np.median(w[ok][idx == i]) for i in range(len(edges) - 1) if (idx == i).any()]
            ax2.plot(mids, meds, "o-", color="#c0392b", label="binned median")
        ax2.set(xlabel="finest-level comparables (point-in-time)", ylabel="~90% interval width (yield bp)",
                title="Width vs evidence (duration-free)")
        ax2.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)
