# Technical notes (companion to SUBMISSION.md)

SUBMISSION.md has an 800-word limit. This file holds the full assumption list, the
information-set policy, the invariant catalogue, the knobs for changed constraints and the
reproduction commands. Every number quoted in SUBMISSION.md comes from
`outputs/metrics.json`, `outputs/bench/bench.json` or `outputs/bench/hotspots.json`, produced
by the commands in the last section.

## 1. Assumptions (all isolated behind `config/default.yaml`)

| # | Assumption | Where | Why / how to change |
|---|---|---|---|
| A1 | **No organiser data**: `data/sample/` is SYNTHETIC (seed 42) | `src/data/synthetic.py` | Spec default; pass real data with `make run INPUT=...` |
| A2 | Input = one row per bond observation; required `bond_id, as_of_date, maturity_date, rating, coupon, price` | `data.*` | Headers match case-, space- and hyphen-insensitively, plus `data.column_aliases` (e.g. `ISIN`, `Clean Price`); extra columns are ignored |
| A2b | Dates: dd/mm vs mm/dd is inferred from unambiguous values; all-ambiguous files are read day-first (Indian convention); ISO is unaffected | `data.date_order` | Set `dayfirst` or `monthfirst` to force |
| A2c | Units: coupons with every positive value ≤ 1 are decimals (×100). If the median price is ≥ 10^0.75 away from `face_value`, prices are rescaled by a power of 10 internally and outputs are returned in input units | `data.coupon_units`, `pricing.price_units` | Set `percent` or `per_face` to disable |
| A2d | Staleness is derived from `last_trade_date` when `days_since_last_trade` is absent | `data.last_trade_date_col` | – |
| A3 | A blank, zero or negative `price` marks a bond **to be priced** | `schema.py` | Such rows are never training labels |
| A4 | Prices are full (dirty) per 100 face; bullet bond; `coupon_frequency` payments/yr; periodic compounding | `pricing.*` | Change `coupon_frequency`; day-count conventions are out of scope |
| A5 | Ratings mapped on a generic AAA..D scale; agency prefixes and (SO)/(CE) suffixes stripped; unknown → imputed median + flag + OOD | `data.rating_scale` | Extend the scale list |
| A6 | **Information set (spec: dated ≤ t)**: comparables use labels of OTHER bonds dated ≤ *t* (leave-one-out); the market level uses strictly earlier days; ACI uses misses strictly before *t* | `features/*`, `conformal/aci.py` | `features.include_same_day: false` gives strictly < t |
| A6b | **Cross-sectional data** (fewer than `split.min_distinct_dates` dates): market level = 0 (no drift to remove), and bonds are split by a deterministic BLAKE2b hash of `bond_id`, because there is no time order to leak along | `split.min_distinct_dates` | Time-based splits whenever a time axis exists |
| A7 | A bond seen in an earlier split is dropped from later splits during evaluation | `split.bond_policy` | Set to `allow` if repeated quotes of one bond are expected |
| A8 | Duplicates: one row per (bond, date) for labels and one per bond for scoring; ties broken by a canonical content key, so the result doesn't depend on row order | `schema.deduplicate` | – |
| A9 | Missing numerics are imputed with the training median (0 if a column is entirely missing) plus a `_was_missing` flag; unseen categories map to `unknown` | `features/builders.py` | – |
| A10 | Fallback without a usable tenor: face value ± `fallback_price_band` | `uncertainty.*` | Domain default, not tuned |
| A11 | Hyper-parameters are small fixed defaults. `residual_over_baseline` and `aci_gamma` were chosen on validation seeds (300–304 and 310–314), never on the test slice or the sample | `model.*`, `conformal.*` | See §4 |

## 2. Information set and leakage policy

* **Splits**: by date only. Boundaries fall on dates, so ties never straddle a boundary, and
  `train.max < calib.min < test.min` is asserted at runtime. Random splits are never used.
* **Features**: comparables use the last `max_comparables` labelled rows of OTHER bonds dated
  ≤ t in the same bucket (recency-weighted median). The row's own label is always excluded,
  even inside a full same-day block. The market level uses strictly earlier days only, so no
  bond's spread can embed the query's yield (second-order leak). Within-day ties are ordered
  by `bond_id`, so results don't depend on row order.
* **Model**: fitted on the train slice only. Calibration and test rows never enter a fit.
* **Calibration**: CQR scores on the calibration slice. ACI feedback consists of realised
  misses dated strictly before the query.
* **Proof**: `test_no_time_leakage` checks future perturbation, single-row own-label perturbation
  and the strict-mode same-day check, plus a disjoint ordered partition.
  `scripts/mutation_check.py` kills 5/5 deliberate leaks: overlapping split, random split,
  own label kept, 30-day look-ahead, and same-day market level.

## 3. Invariant catalogue

| Invariant | Test (`tests/invariants/test_invariants.py::`) |
|---|---|
| No look-ahead in splits or features; own label never used, even second-order | `test_no_time_leakage` |
| Coverage within the binomial band (exchangeable data); sample within ±0.07 | `test_coverage_within_tolerance` |
| Per-segment coverage within the band | `test_per_segment_coverage` |
| Finite-sample CQR guarantee over 300 repetitions | `test_conformal_finite_sample_guarantee` |
| ACI restores coverage under regime shift | `test_shift_adaptation` |
| Nesting lo95 ≤ … ≤ lo50 ≤ point ≤ hi50 ≤ … ≤ hi95 | `test_intervals_nested` |
| Wider intervals for sparser, noisier or OOD inputs | `test_width_grows_with_sparsity` |
| Worse rating ⇒ price not higher (all quantiles) | `test_rating_monotonicity` |
| Higher yield ⇒ lower price | `test_yield_price_monotonicity` |
| Same input and seed ⇒ identical bytes | `test_deterministic` |
| Shuffled rows ⇒ identical per-bond output | `test_row_order_invariance` |
| Finite, positive prices for normal and adversarial input | `test_outputs_finite_positive` |
| Corrupt rows ⇒ fallback rows, run completes | `test_no_crash_on_bad_rows` |
| Behaviour driven by config; no sample literals in `src/` | `test_config_driven` |

Edge cases (`tests/edge_cases/`): empty file, header-only file, missing column, missing file,
single bond (labelled or unlabelled), small data (rolling-origin), all-NaN numeric column,
all-NaN coupon, unseen rating and sector, duplicates (including conflicting duplicates in either
order), maturity in the past or in 2299, zero or negative price, extreme coupon, issue size and
staleness, an input 10× the fixture size, and an empty prediction set.
`tests/edge_cases/test_input_variants.py` re-runs one dataset as each hidden-data variant:
aliased and re-cased headers with extra columns, day-first dates, decimal coupons, prices as a
fraction of par, and a last-trade date in place of staleness. Each must reproduce the canonical
prices, and the CLI must reject bad `--set` overrides with exit code 2.

Unit tests (`tests/unit/`): pricing (par identity, zero-coupon closed form, closed form equals
the cash-flow sum, round trip, monotonicity), CQR order-statistic maths (including k > n),
Mondrian fallback, ACI (update rule, walk-forward strictness, order independence), split logic,
comparables (loop equals vectorised, strictly-before, window cap), imputation and schema, and the
writer contract. Property tests use Hypothesis with `derandomize=True`.

## 4. How to adapt (config only, no code changes)

Any knob below can also be changed for a single run without editing YAML, e.g.
`python -m src.cli run --input f.csv --set conformal.aci_gamma=0.05 --set uncertainty.ood_widen_factor=2`.
Invalid keys or values are rejected with exit code 2.

| New constraint | Change |
|---|---|
| Report 99% instead of 95% | `conformal.levels: [..., 0.99]`, add quantiles `0.005, 0.995`, add fallback bands for `"0.99"` (exercised in `test_config_driven`) |
| Halve the comparables threshold | `features.min_comparables: 2` (affects baseline bucket choice, OOD flag and `comp_level`) |
| Finer and stricter segment calibration | `conformal.min_segment_n` (larger ⇒ more stable qhat, fewer segments) |
| Faster adaptation to regime change | raise `conformal.aci_gamma` (more reactive, noisier widths) |
| Blunt extra safety margin | `conformal.shift_inflation > 1` |
| More conservative on unfamiliar bonds | raise `uncertainty.ood_widen_factor`, tighten `feature_percentile_bounds` |
| Semi-annual coupons | `pricing.coupon_frequency: 2` |
| Larger data / tighter latency | lower `model.max_iter`, `features.max_comparables` |
| Model in yield or price space | `model.target_space: yield \| log_price` |

## 5. Reproduce

```
make run                               # outputs/metrics.json, calibration.png, predictions.csv
make test                              # full suite
make bench                             # outputs/bench/: bench.json, profile.txt, hotspots.json
python -m benchmarks.model_selection   # residual target + ACI gamma choice (validation seeds)
make mutation                          # leakage mutation test (5 mutants)
sh scripts/verify_clean_clone.sh <SHA> # fresh-clone verification
```

Committed evidence lives in `benchmarks/results/`: `bench.json`, `hotspots.json`,
`profile.txt`, `model_selection.json`, and `sample_metrics.json` (the `make run` metrics).
These are copies of the runs quoted in SUBMISSION.md; `outputs/` itself stays uncommitted, as
the spec requires. CI (`.github/workflows/ci.yml`) re-runs lint, tests, the mutation check,
a cache-cold Docker `make run`, `make test` inside the image and `verify_clean_clone.sh` on
every push.

## 6. Design notes worth defending

* **Why walk-forward context.** Calibrating with training-only history made calibration rows
  systematically staler than test rows, which broke exchangeability: 50% bands covered 63%.
  Letting every row (calibration, test, live) see the same information set (labels strictly
  before its own date) fixed the over-coverage without any look-ahead.
* **Why same-day comparables but a strictly-earlier market level.** The spec allows information
  dated ≤ t, and same-day trades of *other* bonds are the freshest evidence a desk has. A
  single-date cross-section would be unusable without them: there would be no history and
  every row would fall back. The market level stays strictly earlier for a different reason:
  if bond j's spread were measured against a level containing bond i's same-day yield, i's
  own label would reach i's comparables through j. The leakage test perturbs single rows to
  prove this can't happen, and a dedicated mutant shows the test catches it.
* **Why ACI and not `shift_inflation`.** A multiplicative margin on q̂ cannot follow a noise
  regime change (×1.3 recovers 90% coverage only from .794 to .818). ACI (Gibbs & Candès,
  2021) updates α once per feedback date, so its dynamics don't depend on trading volume.
  Its guarantee is on long-run date-averaged coverage rather than per point.
* **Why the rating projection.** sklearn re-fits quantile-loss leaf values after each tree,
  which can violate `monotonic_cst`. Averaging the running max from below with the running
  min from above, over the training rating grid, is monotone by construction and equals f
  whenever f is already monotone.
* **Why a closed-form annuity.** The yield solver calls the pricer 80 times per bond. The
  geometric-series form is O(1) instead of O(coupons), with expm1/log1p kept exact as r → 0.
  It gave 17× on the solver and is tested against the explicit cash-flow sum.
* **Negative results kept.** Threading the 9 quantile fits ran 0.43–0.87× (GIL), and
  `np.unique(axis=0)` ran 0.6×. Both were measured and rejected.
