**Run:** `make run` (builds the pinned Docker image, prices the sample, writes `outputs/`)
**Test:** `make test` (89 unit, invariant and edge-case tests, ~35 s on CI)
**Runtime:** 34 s for a cache-cold `docker build` + run on GitHub Actions (ubuntu-24.04); ~10 s once built
**Outputs:** `outputs/predictions.csv`, `eval_predictions.csv`, `metrics.json`, `calibration.png`, `diagnostics.csv`
**Prerequisites:** Docker + GNU make only (no network at runtime, no API keys). Without Docker, `make run` falls back to the local `python` (3.11).

---

<div align="center">

# 📈 Illiquid Asset Valuation & Uncertainty Calibration

**Price bonds that rarely trade, with prediction intervals you can trust.**

[![CI](https://github.com/vermaaryan11/yubi-challenge-/actions/workflows/ci.yml/badge.svg)](https://github.com/vermaaryan11/yubi-challenge-/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11.9-3776AB?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/docker-digest--pinned-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-89%20passing-brightgreen)
![Typing](https://img.shields.io/badge/mypy-strict-blue)
![Lint](https://img.shields.io/badge/lint-ruff-D7FF64)

*Yubi Challenge · Problem 2 · Aryan Verma (VIT Chennai, 23BCE1562)*

</div>

---

## ✨ At a glance

For every bond without a fresh trade, the engine returns a **point price** and **nested 50 / 80 / 90 / 95 % prediction intervals**. The intervals:

- **cover at their stated rate** on later, unseen bonds, guaranteed by hand-written conformal prediction;
- **adapt when the market regime shifts**, using Adaptive Conformal Inference;
- **widen automatically** for stale, data-poor or unusual bonds, which are also flagged `low`;
- **never crash on bad rows**: each row falls back model → matrix baseline → wide fallback.

| Metric (held-out, synthetic data) | Result |
|---|---|
| 90 % interval coverage, 10 independent datasets | **0.908 ± 0.016** |
| Price error vs matrix-pricing baseline (MAE) | **2.18 vs 2.61**, about 17 % better |
| Interval width vs baseline at equal coverage | **about 14 % narrower** |
| 90 % coverage after a regime shift: plain CQR → ACI | **0.794 → 0.868** |
| 10× stress input (40,000 rows) | completes, all outputs valid |
| Cold Docker build + full run (CI) | **34 s** |

![Held-out calibration and width vs evidence](docs/calibration.png)

> **Data note:** no organiser sample was provided, so `data/sample/` is **SYNTHETIC**, generated with a fixed seed (`src/data/synthetic.py`). To use real data, run `make run INPUT=path/to/file.csv`.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph IN["📥 Input"]
        CSV[("Bond CSV<br/>trades + bonds to price")]
    end

    subgraph DATA["🧹 Data layer"]
        V["Schema validation<br/>aliases · date order · units"]
        D["Dedup + time split<br/>(cross-sectional if 1 date)"]
    end

    subgraph FEAT["🧮 Point-in-time features"]
        M["Market level<br/>(strictly earlier days)"]
        C["Leave-one-out comparables<br/>rating × tenor × sector"]
    end

    subgraph MODEL["🤖 Models"]
        B["Matrix-pricing baseline"]
        Q["9 × HistGradientBoosting<br/>quantile residual models<br/>+ rating-monotone projection"]
    end

    subgraph CAL["🎯 Calibration"]
        CQR["Mondrian CQR<br/>per rating × tenor segment"]
        ACI["Adaptive Conformal<br/>Inference (γ = 0.01)"]
    end

    subgraph SAFE["🛡️ Safety"]
        O["OOD detector<br/>range · kNN · sparsity · staleness"]
        F["Fallback chain<br/>model → baseline → wide"]
    end

    subgraph OUT["📤 Output"]
        P[("predictions.csv<br/>metrics.json<br/>calibration.png")]
    end

    CSV --> V --> D --> M & C
    M & C --> B --> Q --> CQR --> ACI --> O --> F --> P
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
| Plots | **matplotlib** (Agg) | Reliability diagram and width-vs-evidence panel |
| Testing | **pytest** + **Hypothesis** (derandomised) | Unit, invariant, edge-case and property tests |
| Quality | **ruff**, **mypy** (strict) | Lint and static typing gate |
| Packaging | **Docker** (`python:3.11.9-slim@sha256`), **pip-tools** lock with hashes | Fully reproducible builds |
| CI | **GitHub Actions** (actions pinned by SHA) | Cold build, tests in image, fresh-clone verification |

---

## 🚀 Quick start

```bash
git clone https://github.com/vermaaryan11/yubi-challenge-.git
cd yubi-challenge-
make run          # build + price the sample  -> outputs/
make test         # 89 tests
```

| Command | What it does |
|---|---|
| `make run` | Docker build (cached) and an end-to-end run on the sample |
| `make run-local` | The same run with the local interpreter (`PYTHON=...`) |
| `make test` | pytest suite (inside Docker when available) |
| `make lint` | ruff + mypy |
| `make bench` | Multi-seed, regime shift, latency, 10× stress, profiling, hot-spot before/after |
| `make mutation` | Plants 5 deliberate leakage bugs and checks the tests catch every one |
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

- headers match case-insensitively, and aliases such as `ISIN` and `Clean Price` work;
- day-first dates are detected;
- decimal coupons are converted to percent;
- prices quoted as a fraction of par are rescaled, and outputs come back in your units;
- a `years_to_maturity` or `last_trade_date` column can stand in for the missing one;
- a single-date snapshot works too.

**Output:** `predictions.csv` has one row per bond, in input order, with these columns:

```
bond_id, point, lo_50, hi_50, lo_80, hi_80, lo_90, hi_90, lo_95, hi_95, confidence_flag, method
```

Every price is finite and positive, and the bands are always nested.

---

## 🔒 Guarantees, enforced by tests

| Invariant | Test |
|---|---|
| No look-ahead; a bond never sees its own price, not even indirectly | `test_no_time_leakage` (+ 5/5 mutants killed) |
| Coverage within statistical tolerance, overall and per segment | `test_coverage_within_tolerance`, `test_per_segment_coverage` |
| Adapts to regime shifts | `test_shift_adaptation` |
| Nested bands; worse rating or higher yield ⇒ lower price | `test_intervals_nested`, `test_rating_monotonicity`, `test_yield_price_monotonicity` |
| Byte-identical reruns, independent of row order | `test_deterministic`, `test_row_order_invariance` |
| Corrupt rows never crash the run | `test_no_crash_on_bad_rows`, `test_outputs_finite_positive` |

---

## 📂 Repository layout

```
yubi-challenge-/
├── README.md · SUBMISSION.md · Dockerfile · Makefile
├── requirements.in · requirements.lock (hashed) · pyproject.toml
├── config/default.yaml        # every tunable
├── data/sample/               # SYNTHETIC sample + hidden truth
├── src/
│   ├── data/                  # schema, loader, split, synthetic
│   ├── features/              # point-in-time builders, comparables
│   ├── baseline/              # matrix pricing
│   ├── model/                 # quantile model, target spaces
│   ├── conformal/             # cqr, mondrian, aci
│   ├── uncertainty/           # ood, fallback
│   ├── evaluation/            # metrics, calibration, plots
│   └── io/                    # exact output writer
├── tests/                     # unit · invariants · edge_cases
├── benchmarks/                # bench, hotspots, model selection, results/
├── scripts/                   # verify_clean_clone.sh, mutation_check.py
└── docs/TECHNICAL_NOTES.md    # assumptions, design defence, config guide
```

---

## 📚 Further reading

- **[SUBMISSION.md](SUBMISSION.md)**: the technical report (problem, approach, benchmarks, trade-offs, AI audit log).
- **[docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md)**: full assumptions, invariant catalogue, and a config guide for changing constraints.
- **[benchmarks/results/](benchmarks/results/)**: raw evidence behind every quoted number.

<div align="center"><sub>Built by Aryan Verma · VIT Chennai</sub></div>
