**Run:** `make run` (builds the pinned Docker image, prices the sample, writes `outputs/`)
**Test:** `make test` (89 unit, invariant and edge-case tests, ~35 s on CI)
**Runtime:** 34 s for a cache-cold `docker build` + run on GitHub Actions (ubuntu-24.04); ~10 s once built
**Outputs:** `outputs/predictions.csv`, `eval_predictions.csv`, `metrics.json`, `calibration.png`, `diagnostics.csv`
**Prerequisites:** Docker + GNU make only (no network at runtime, no API keys). Without Docker, `make run` falls back to the local `python` (3.11).

---

# Illiquid Asset Valuation & Uncertainty Calibration (Problem 2)

[![ci](https://github.com/vermaaryan11/yubi-challenge-/actions/workflows/ci.yml/badge.svg)](https://github.com/vermaaryan11/yubi-challenge-/actions/workflows/ci.yml)

This is an inference engine that prices bonds that rarely trade. For each bond it outputs a
**point price** and **50/80/90/95 % prediction intervals**. The intervals are calibrated by
conformalized quantile regression (CQR) with Mondrian (segment-aware) calibration. They widen
automatically for data-poor, stale or out-of-distribution bonds.

![Held-out calibration and width vs evidence](docs/calibration.png)

> **Data note:** no organiser sample was provided, so `data/sample/synthetic_bonds.csv` is
> **SYNTHETIC**, generated with a fixed seed by `make sample` (`src/data/synthetic.py`). Swap in
> real data with `make run INPUT=path/to/file.csv`. The column names are set in `config/default.yaml`.

## Commands

| command | what it does |
|---|---|
| `make run` | Docker build (cached) and an end-to-end run on the sample |
| `make run-local` | Same run with the local interpreter (`PYTHON=...`) |
| `make test` | pytest suite (in Docker when available) |
| `make lint` | ruff and mypy (strict typing on `src/`) |
| `make bench` | Multi-seed, shift experiment, latency, 10x stress, cProfile and hot-spot before/after timings into `outputs/bench/` (not part of `run`) |
| `make mutation` | Breaks the splitter, comparables and market level on purpose (5 mutants) and confirms the leakage test fails |
| `make verify` | `scripts/verify_clean_clone.sh`: fresh clone of the exact SHA, gates, test, timed run, determinism check |
| `make lock` | Regenerate `requirements.lock` (all pins with hashes) from `requirements.in` |

CLI: `python -m src.cli run --input <csv> --out outputs --mode both|evaluate|predict`.
Invalid input exits with code 2 and a one-line message, never a traceback.
To change any config value for one run, add `--set KEY=VALUE`, for example
`--set conformal.aci_gamma=0.05 --set uncertainty.ood_widen_factor=2`.

## Input format (default contract, configurable)

One row per bond observation: `bond_id, as_of_date, maturity_date, rating, coupon (%), price`
are required. `sector, issuer_type, seniority, issue_size, days_since_last_trade` are optional.
Rows with a blank, zero or negative `price` are the **bonds to be priced**. Rows with a valid
price are labelled history.

Files formatted differently are accepted without edits:

* Headers match case-insensitively, and common aliases work (`ISIN`, `Trade Date`, `Clean Price`, …).
* Day-first dates are detected.
* Decimal coupons are converted to percent.
* Prices quoted as a fraction of par or per 1000 face are rescaled, and outputs come back in the same units.
* A `last_trade_date` column can stand in for staleness.

Every adaptation is logged and recorded in `metrics.json` under `input`.

## Output format

`predictions.csv` has one row per bond to be priced, in input order. Its columns are:
`bond_id, point, lo_50, hi_50, lo_80, hi_80, lo_90, hi_90, lo_95, hi_95, confidence_flag, method`.
`confidence_flag` is one of {high, medium, low} and `method` is one of {model, baseline, fallback}.
Every price is finite and positive, and the intervals are nested.

See **SUBMISSION.md** for the approach, architecture, invariants, results and limitations, and
**docs/TECHNICAL_NOTES.md** for the full assumption list, invariant catalogue and config knobs.
