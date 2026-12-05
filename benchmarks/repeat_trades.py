"""Repeat-trade benchmark (NOT part of `make run`). All data here is SYNTHETIC.

The shipped sample has one row per bond, so the own-last-trade route never fires in `make run`.
This builds 1,000 bonds x 4 trades, 5 days apart, with the generator the tests use
(``tests.conftest.repeat_trades``: a persistent bond effect that no feature explains, plus a random
walk), evaluates it with ``split.bond_policy=allow`` (held-out rows may be bonds that traded before)
and prints the own-last-trade comparison (naive last price vs model only vs final) and the coverage
per route. Artefacts go to ``<out>/run`` (same files as `make run` writes).

Usage: python -m benchmarks.repeat_trades [--out outputs/repeat_trades] [--bonds 1000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.runner import run
from src.summary import print_summary
from tests.conftest import repeat_trades

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "default.yaml"


def main() -> None:
    """Generate the repeat-trade file, evaluate it, print the summary and the per-route report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/repeat_trades")
    ap.add_argument("--bonds", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = repeat_trades(load_config(CONFIG), n_bonds=args.bonds)
    csv = out / "repeat_trades.csv"
    data.to_csv(csv, index=False, lineterminator="\n")
    cfg = load_config(CONFIG, {"split.bond_policy": "allow"})
    metrics = run(cfg, csv, out / "run", "evaluate")
    print_summary(metrics, str(out / "run"))
    ev = metrics["evaluation"]
    assert isinstance(ev, dict)
    report = {"rows": len(data), "bonds": int(data["bond_id"].nunique()),
              "last_trade": ev["last_trade"], "coverage_by_route": ev["by_method"]}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
