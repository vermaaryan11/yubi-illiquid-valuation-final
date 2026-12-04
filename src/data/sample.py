"""Writes the SYNTHETIC sample used by ``make run`` (no organiser sample was provided)."""

from __future__ import annotations

from pathlib import Path

from src.config import AppConfig
from src.data.synthetic import generate

SAMPLE_NAME = "synthetic_bonds.csv"
TRUTH_NAME = "synthetic_truth_hidden.csv"


def write_sample(cfg: AppConfig, out_dir: Path) -> Path:
    """Generate the seeded sample (+ hidden ground truth, never read by the pipeline)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = generate(cfg)
    path = out_dir / SAMPLE_NAME
    data.frame.to_csv(path, index=False, lineterminator="\n")
    data.truth.to_csv(out_dir / TRUTH_NAME, index=False, lineterminator="\n")
    return path
