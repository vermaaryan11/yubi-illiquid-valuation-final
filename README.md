**Run:** `make run` (builds the pinned Docker image, prices the sample, writes `outputs/`)
**Test:** `make test` (105 unit, invariant and edge-case tests, ~65 s in the container on an i5-13500H laptop with 16 GB)
**Runtime:** ~15 s once the image is built (same laptop); a cache-cold `docker build` + run takes 55 s on GitHub Actions (ubuntu-24.04) and 3–13 min on a home link (download-bound: 108 MB of wheels)
**Outputs:** `outputs/predictions.csv`, `eval_predictions.csv`, `metrics.json`, `calibration.png`, `diagnostics.csv`
**Prerequisites:** Docker + GNU make (no network at runtime, no API keys). No `make`? Use the two `docker` commands under [Run without make](#run-without-make). Without Docker, `make run` falls back to the local `python` (3.11).

---

<div align="center">

# 📈 Illiquid Asset Valuation & Uncertainty Calibration

**Price bonds that rarely trade, with prediction intervals you can trust.**

[![CI](https://github.com/vermaaryan11/yubi-illiquid-valuation/actions/workflows/ci.yml/badge.svg)](https://github.com/vermaaryan11/yubi-illiquid-valuation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11.9-3776AB?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/docker-digest--pinned-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-105%20passing-brightgreen)
![Typing](https://img.shields.io/badge/mypy-disallow__untyped__defs-blue)
![Lint](https://img.shields.io/badge/lint-ruff-D7FF64)

*Yubi Challenge · Problem 2 · Aryan Verma (VIT Chennai, 23BCE1562)*

</div>

---

## ✨ At a glance

For every bond without a fresh trade, the engine returns a **point price** and **nested 50 / 80 / 90 / 95 % prediction intervals**. The intervals:

- **cover at their stated rate** on later, unseen bonds, guaranteed by hand-written conformal prediction;
- **adapt when the market regime shifts**, using Adaptive Conformal Inference;
- **widen automatically** for stale, data-poor or unusual bonds, which are also flagged `low`;
- **use a bond's own recent trade** when it has one: the trade is carried to today (market move, pull to par) with its own calibrated interval;
- **never crash on bad rows**: each row falls back last trade → model → matrix baseline → wide fallback.

| Metric (held-out, synthetic data) | Result |
|---|---|
| 90 % interval coverage, 10 independent datasets | **0.908 ± 0.016** |
| Price error vs matrix-pricing baseline (MAE) | **2.18 vs 2.61**, about 17 % better |
| Yield error on the sample hold-out (MAE) | **41.4 vs 51.0 bp** (bootstrap 95 % CI of the price-MAE gain: 0.32–0.62) |
| Interval width vs baseline at equal coverage | **12.8 % narrower** at 90 % (11–19 % across levels) |
| 90 % coverage after a regime shift: plain CQR → ACI | **0.794 → 0.868** |
| 10× stress input (40,000 rows) | completes, all outputs valid |
| Cache-cold Docker build + full run | **55 s** on GitHub Actions; 3–13 min on a home link (download-bound) |
| Real NSE trades, next day (not shipped; see TECHNICAL_NOTES §6) | MAE **2.23 → 0.70**; bonds that traded the day before **1.97 → 0.298** (= "same as yesterday") |

![Held-out calibration, width vs evidence and PIT histogram](docs/calibration.png)

> **Data note:** no organiser sample was provided, so `data/sample/` is **SYNTHETIC**, generated with a fixed seed (`src/data/synthetic.py`). Its generator shares the model's pricer and features, so the synthetic numbers are a best case ([TECHNICAL_NOTES §7](docs/TECHNICAL_NOTES.md#7-limits-of-the-evidence)). To use real data, run `make run INPUT=path/to/file.csv`.

---

## 🏗️ Architecture

```mermaid
flowchart TB
    CSV[("Bond CSV: trades + bonds to price")]

    subgraph DATA["1 · Data layer"]
        direction LR
        V["Schema validation<br/>aliases, date order, units"] --> D["Dedup + time split<br/>cross-sectional if one date"]
    end

    subgraph FEAT["2 · Point-in-time features"]
        direction LR
        M["Market level<br/>strictly earlier days"] ~~~ C["Leave-one-out comparables<br/>rating × tenor × sector"]
    end

    subgraph MODEL["3a · Model route"]
        direction LR
        B["Matrix-pricing<br/>baseline"] --> Q["9 quantile HGB models<br/>+ rating-monotone projection"]
    end

    subgraph LT["3b · Own-last-trade route"]
        L["Bond traded ≤ 30 days ago:<br/>carry its spread + conformal band"]
    end

    subgraph CAL["4 · Calibration"]
        direction LR
        CQR["Mondrian CQR<br/>per rating × tenor"] --> ACI["Adaptive conformal<br/>inference, γ = 0.01"]
    end

    subgraph SAFE["5 · Safety"]
        direction LR
        O["OOD detector<br/>range, kNN, sparsity, staleness"] --> F["Fallback chain<br/>last trade → model → baseline → wide"]
    end

    OUT[("predictions.csv · metrics.json · calibration.png")]

    CSV --> DATA --> FEAT
    FEAT --> MODEL --> CAL --> SAFE
    FEAT --> LT --> SAFE
    SAFE --> OUT
```

### Execution flow

```mermaid
sequenceDiagram
    participant U as make run
    participant E as evaluate()
    participant P as predict()
    U->>E: labelled rows
    E->>E: time split: train │ calib │ test
    E->>E: fit on train, calibrate on calib
    E-->>U: held-out coverage, MAE, pinball, plot
    U->>P: all labelled + unlabelled rows
    P->>P: fit, calibrate on most recent slice
    P-->>U: predictions.csv (input order)
```

---

## 🧰 Technology stack

| Layer | Technology | Why |
|---|---|---|
| Language | **Python 3.11.9** | Typed, fast numerical ecosystem |
| Numerics | **NumPy 2.1**, **pandas 2.2** | Vectorised sliding windows, closed-form bond pricing |
| ML | **scikit-learn 1.5** (`HistGradientBoostingRegressor`, quantile loss) | No native build; fast and deterministic |
| Uncertainty | Hand-written **CQR + Mondrian + ACI** | Finite-sample guarantee; ~30 readable lines each |
| Config | **pydantic v2** + **PyYAML** | Every threshold typed and validated in one YAML |
| Plots | **matplotlib** (Agg) | Reliability diagram, width-vs-evidence panel, PIT histogram |
| Testing | **pytest** + **Hypothesis** (derandomised) | Unit, invariant, edge-case and property tests |
| Quality | **ruff**, **mypy** (`disallow_untyped_defs`, `check_untyped_defs`) | Lint and static typing gate (in `requirements-dev.lock`, kept out of the image) |
| Packaging | **Docker** (`python:3.11.9-slim@sha256`), **pip-tools** lock with hashes | Fully reproducible builds |
| CI | **GitHub Actions** (actions pinned by SHA) | Cold build, tests in image, fresh-clone verification |

---

## 🚀 Quick start

```bash
git clone https://github.com/vermaaryan11/yubi-illiquid-valuation.git
cd yubi-illiquid-valuation
make run          # build + price the sample  -> outputs/
make test         # 105 tests
```

### Run without make

The same two steps `make run` performs, for machines without GNU make:

```bash
# Linux / macOS
docker build -t yubi-illiquid-valuation:1.0.0 .
mkdir -p outputs   # create it first, so it is yours and not root's
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$(pwd)/outputs:/app/outputs" yubi-illiquid-valuation:1.0.0 \
    run --input data/sample/synthetic_bonds.csv --out outputs
```

```bash
# Windows Git Bash (MSYS_NO_PATHCONV=1 stops Git Bash rewriting /tmp and /app; pwd -W gives Docker the Windows path)
docker build -t yubi-illiquid-valuation:1.0.0 .
mkdir -p outputs
MSYS_NO_PATHCONV=1 docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$(pwd -W)/outputs:/app/outputs" yubi-illiquid-valuation:1.0.0 \
    run --input data/sample/synthetic_bonds.csv --out outputs
```

```powershell
# Windows PowerShell
docker build -t yubi-illiquid-valuation:1.0.0 .
docker run --rm --network none -e HOME=/tmp -v "${PWD}/outputs:/app/outputs" yubi-illiquid-valuation:1.0.0 run --input data/sample/synthetic_bonds.csv --out outputs
```

Tests in the image: `docker run --rm --network none --entrypoint python yubi-illiquid-valuation:1.0.0 -m pytest`.

| Command | What it does |
|---|---|
| `make run` | Docker build (cached) and an end-to-end run on the sample |
| `make run-local` | The same run with the local interpreter (`PYTHON=...`) |
| `make test` | pytest suite (inside Docker when available) |
| `make lint` | ruff + mypy |
| `make bench` | Multi-seed, regime shift, latency, 10× stress, profiling, hot-spot before/after |
| `python -m benchmarks.repeat_trades` | Own-last-trade route on SYNTHETIC repeat trades (the sample has none) vs naive last price and model alone |
| `make mutation` | Plants 6 deliberate leakage bugs and checks the tests catch every one |
| `make verify` | Fresh clone of the exact commit: gates, tests, timed run, determinism |

**Live constraint changes, no YAML edits:**

```bash
python -m src.cli run --input data/sample/synthetic_bonds.csv \
    --set conformal.aci_gamma=0.05 --set uncertainty.ood_widen_factor=2
```

---

## 📄 Data contract

**Input:** one row per bond observation.

- **Required:** `bond_id, as_of_date, maturity_date, rating, coupon (%), price`.
- **Optional:** `sector, issuer_type, seniority, issue_size, days_since_last_trade`.
- Rows with a blank, zero or negative `price` are the bonds to be priced.

Files formatted differently are accepted without edits:

- headers match case-insensitively, and aliases such as `ISIN` and `Clean Price` work (for clean quotes add `--set pricing.price_convention=clean`, which subtracts accrued interest);
- day-first dates are detected;
- decimal coupons are converted to percent;
- prices quoted as a fraction of par are rescaled, and outputs come back in your units;
- a `years_to_maturity` or `last_trade_date` column can stand in for the missing one;
- a single-date snapshot works too.

**Output:** `predictions.csv` has one row per bond, in input order, with these columns:

```
bond_id, point, lo_50, hi_50, lo_80, hi_80, lo_90, hi_90, lo_95, hi_95, confidence_flag, method
```

`method` is `last_trade`, `model`, `baseline` or `fallback`. Every price is finite and positive, and the bands are always nested. `metrics.json` adds errors in yield bp, coverage by staleness and by month, bootstrap CIs, PIT bins, the own-last-trade comparison and a ±100/+150 bp rate-shock table.

---

## 🔒 Guarantees, enforced by tests

| Invariant | Test |
|---|---|
| No look-ahead; a bond never sees its own price, not even indirectly or through its last trade | `test_no_time_leakage` (+ 6/6 mutants killed) |
| Coverage within statistical tolerance, overall and per segment | `test_coverage_within_tolerance`, `test_per_segment_coverage` |
| Adapts to regime shifts | `test_shift_adaptation` |
| Nested bands; worse rating or higher yield ⇒ lower price | `test_intervals_nested`, `test_rating_monotonicity`, `test_yield_price_monotonicity` |
| Byte-identical reruns, independent of row order | `test_deterministic`, `test_row_order_invariance` |
| Corrupt rows never crash the run | `test_no_crash_on_bad_rows`, `test_outputs_finite_positive` |
| No price above face + all remaining coupons, undiscounted, for yields ≥ 0 | `test_prices_within_undiscounted_cashflows` |
| Features and levels come from config (e.g. drop rating) | `test_feature_list_is_config_driven`, `test_config_driven` |

---

## 📂 Repository layout

```
yubi-illiquid-valuation/
├── README.md · SUBMISSION.md · Dockerfile · Makefile
├── requirements.in/.lock (image, hashed) · requirements-dev.in/.lock (+ ruff, mypy) · pyproject.toml
├── config/default.yaml        # every tunable
├── data/sample/               # SYNTHETIC sample + hidden truth
├── src/
│   ├── data/                  # schema, loader, split, synthetic
│   ├── features/              # point-in-time builders, comparables
│   ├── baseline/              # matrix pricing
│   ├── model/                 # quantile model, own last trade, target spaces
│   ├── conformal/             # cqr, mondrian, aci, interval helpers
│   ├── uncertainty/           # ood, fallback
│   ├── evaluation/            # metrics, calibration, breakdowns, rate shock, plots
│   └── io/                    # exact output writer
├── tests/                     # unit · invariants · edge_cases
├── benchmarks/                # bench, hotspots, model selection, repeat trades, results/
├── scripts/                   # verify_clean_clone.sh, mutation_check.py
└── docs/TECHNICAL_NOTES.md    # assumptions, design defence, config guide
```

---

## 📚 Further reading

- **[SUBMISSION.md](SUBMISSION.md)**: the technical report (problem, approach, benchmarks, trade-offs, AI audit log).
- **[docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md)**: full assumptions, invariant catalogue, and a config guide for changing constraints.
- **[benchmarks/results/](benchmarks/results/)**: raw evidence behind every quoted number.

<div align="center"><sub>Built by Aryan Verma · VIT Chennai</sub></div>
