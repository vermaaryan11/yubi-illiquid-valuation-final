# Technical notes (companion to SUBMISSION.md)

SUBMISSION.md has an 800-word limit. This file holds the full assumption list, the
information-set policy, the invariant catalogue, the knobs for changed constraints and the
reproduction commands. Every number quoted in SUBMISSION.md comes from
`outputs/metrics.json`, `outputs/bench/bench.json`, `outputs/bench/hotspots.json` or
`outputs/repeat_trades/run/metrics.json`, produced by the commands in §5, except the real-data
check in §6 (data not shipped) and the build and test-suite times. Timings are wall-clock on
one laptop (Intel i5-13500H, 16 GB RAM) unless marked CI. §7 lists what the evidence does not show.

## 1. Assumptions (all isolated behind `config/default.yaml`)

| # | Assumption | Where | Why / how to change |
|---|---|---|---|
| A1 | **No organiser data**: `data/sample/` is SYNTHETIC (seed 42) | `src/data/synthetic.py` | Spec default; pass real data with `make run INPUT=...` |
| A2 | Input = one row per bond observation; required `bond_id, as_of_date, maturity_date, rating, coupon, price` | `data.*` | Headers match case-, space- and hyphen-insensitively, plus `data.column_aliases` (e.g. `ISIN`, `Clean Price`); extra columns are ignored |
| A2b | Dates: dd/mm vs mm/dd is inferred from unambiguous values; all-ambiguous files are read day-first (Indian convention); ISO is unaffected | `data.date_order` | Set `dayfirst` or `monthfirst` to force |
| A2c | Units: coupons with every positive value ≤ 1 are decimals (×100). If the median price is ≥ 10^0.75 away from `face_value`, prices are rescaled by a power of 10 internally and outputs are returned in input units | `data.coupon_units`, `pricing.price_units` | Set `percent` or `per_face` to disable |
| A2d | Staleness is derived from `last_trade_date` when `days_since_last_trade` is absent | `data.last_trade_date_col` | – |
| A3 | A blank, zero or negative `price` marks a bond **to be priced** | `schema.py` | Such rows are never training labels |
| A4 | Prices are full (dirty) per 100 face by default; bullet bond; one `coupon_frequency` for every bond; periodic compounding; year fractions Actual/365.25 | `pricing.*` | `pricing.price_convention: clean` subtracts accrued interest (coupon per period × elapsed fraction) for clean quotes such as NSE trade reports. Per-bond frequency, business-day calendars and ACT/ACT or 30/360 are out of scope |
| A5 | Ratings mapped on a generic AAA..D scale; agency prefixes and (SO)/(CE) suffixes stripped; unknown → imputed median + flag + OOD | `data.rating_scale` | Extend the scale list |
| A6 | **Information set (spec: dated ≤ t)**: comparables use labels of OTHER bonds dated ≤ *t* (leave-one-out); the market level uses strictly earlier days; ACI uses misses strictly before *t* | `features/*`, `conformal/aci.py` | `features.include_same_day: false` gives strictly < t |
| A6b | **Cross-sectional data** (fewer than `split.min_distinct_dates` dates): market level = 0 (no drift to remove), and bonds are split by a deterministic BLAKE2b hash of `bond_id`, because there is no time order to leak along | `split.min_distinct_dates` | Time-based splits whenever a time axis exists |
| A7 | A bond seen in an earlier split is dropped from later splits during evaluation ("how well do we price a bond we have never seen?") | `split.bond_policy` | Set to `allow` to evaluate repeat trades of one bond as well ("what is the next trade worth?"); predict mode always uses every earlier trade |
| A8 | Duplicates: one row per (bond, date) for labels and one per bond for scoring; ties broken by a canonical content key, so the result doesn't depend on row order | `schema.deduplicate` | – |
| A9 | Missing numerics are imputed with the training median (0 if a column is entirely missing) plus a `_was_missing` flag; unseen categories map to `unknown` | `features/builders.py` | – |
| A10 | Fallback without a usable tenor: face value ± `fallback_price_band` | `uncertainty.*` | Domain default, not tuned |
| A11 | Hyper-parameters are small fixed defaults. `residual_over_baseline` and `aci_gamma` were chosen on validation seeds (300–304 and 310–314), never on the test slice or the sample | `model.*`, `conformal.*` | See §4 |
| A12 | A bond whose own trade is at most `max_age_days` old (strictly earlier date) is priced by carrying that trade's spread to *t*; its interval is split-conformal on earlier repeat trades, or the model's width when fewer than `min_calibration_n` exist (flag `medium`) | `last_trade.*` | `last_trade.enabled: false` turns the route off |
| A13 | Model features are the list in `model.features` (categorical codes from `data.categorical` are added) | `model.*` | Delete a name to drop that feature, e.g. `rating_ord` and `rating_was_missing` |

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
  `scripts/mutation_check.py` kills 6/6 deliberate leaks: overlapping split, random split,
  own label kept, 30-day look-ahead, same-day market level, and an own-last-trade lookup that
  may use the bond's own same-day trade.
* **Own last trade**: the carried trade is the same bond's most recent label dated strictly
  before *t* (`merge_asof`, `allow_exact_matches=False`), at most `last_trade.max_age_days` old.
  Its calibration pairs come from labelled rows before the test slice only (time split: dated
  before the first test date; cross-sectional split: bonds not in test).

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
| No price above face + all remaining coupons, undiscounted (yields ≥ 0) | `test_prices_within_undiscounted_cashflows` (+ `test_price_never_exceeds_undiscounted_cashflows`) |
| Model features come from config; rating can be dropped; unknown names refused | `test_feature_list_is_config_driven` |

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
the cash-flow sum in both conventions, round trip, monotonicity, accrued interest, clean price
continuous across a coupon date, price ≤ undiscounted cash flows), the own-last-trade route
(strictly earlier lookup, calibration threshold, repeat-trade routing beats the model and covers,
uncalibrated fallback, off switch), held-out breakdowns (bp errors, staleness buckets, seeded
bootstrap, PIT bins flat for a calibrated forecast) and the rate shock, CQR order-statistic maths (including k > n),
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
| Price without the rating | remove `rating_ord`, `rating_was_missing` from `model.features` (`test_feature_list_is_config_driven`) |
| Clean price quotes (e.g. NSE) | `pricing.price_convention: clean`; monthly payers `pricing.coupon_frequency: 12` |
| Score repeat trades of one bond too | `split.bond_policy: allow` |
| Never use a bond's own last trade | `last_trade.enabled: false` |

## 5. Reproduce

```
make run                               # outputs/metrics.json, calibration.png, predictions.csv
make test                              # full suite
make bench                             # outputs/bench/: bench.json, profile.txt, hotspots.json
python -m benchmarks.model_selection   # residual target + ACI gamma choice (validation seeds)
python -m benchmarks.repeat_trades     # own-last-trade route on SYNTHETIC repeat trades
make mutation                          # leakage mutation test (6 mutants)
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
* **Why nesting is enforced by clipping.** Each level has its own quantile pair, q̂ and ACI α,
  so raw bands can cross; clipping each band outward to the hull of every narrower band makes
  nesting hold by construction and can only raise coverage, at the cost of collapsed bounds
  (lo_95 = lo_90 in 126 of the sample's 741 held-out rows; some adjacent pair coincides in 215).
* **Why a closed-form annuity.** The yield solver calls the pricer 80 times per bond. The
  geometric-series form is O(1) instead of O(coupons), with expm1/log1p kept exact as r → 0.
  It gave 17× on the solver and is tested against the explicit cash-flow sum.
* **Why carry the bond's own last trade.** Comparables only see *other* bonds. On real NSE
  trades (below), "same price as yesterday" beat the model 6.6× on bonds that had traded
  the day before. The carried spread is that rule plus the market move and pull to par, and it
  is anchored on the observed price, so a yield clipped to the bounds can't distort it. The carry
  has no fitted parameters, so every earlier repeat-trade pair is a valid conformal calibration
  point; scores are divided by √age because spread changes grow like a random walk.
* **What the PIT histogram shows.** On the sample's newest slice, 57.8% of true prices land
  above the predicted median: the point is biased slightly low, a drift that the strictly-earlier
  market level does not remove. The bands still cover (bootstrap 95% CI of 90% coverage: .900–.939)
  because they are wide enough, but the point estimate has room to improve.
* **Real-data check (data not shipped).** Two days of public NSE corporate-bond trades
  (3–4 Dec 2026) joined to CDSL bond details: 1,187 rows, 723 bonds. The files are not
  committed (licensing), so these numbers are not reproducible from the repo.
  *Next day* (price 603 bonds on 4 Dec from 3 Dec trades only, `--mode predict`):
  MAE 2.23 before this route → 0.70 with it and `price_convention: clean`; on the 464 bonds
  that traded the day before 1.97 → 0.298 (naive "same as yesterday": 0.298); 90% coverage .962.
  *Same day* (cross-sectional hold-out of 236 bonds, `--mode evaluate`, clean): MAE 0.58 vs
  baseline 1.02, coverage .568/.869/.932/.975; the 93 carried rows have calibrated intervals
  covering .570/.806/.903/.968 with MAE 0.242 (model alone 0.713). Under the default dirty
  convention the carried rows cover only .849 at 90%, which is why clean quotes need the switch.
* **Negative results kept.** Threading the 9 quantile fits ran 0.43–0.87× (GIL), and
  `np.unique(axis=0)` ran 0.6×. Both were measured and rejected.

## 7. Limits of the evidence

* **The synthetic numbers are a best case.** `src/data/synthetic.py` prices with the same
  pricer the model inverts, builds the spread additively from features the model sees (rating,
  √tenor, sector, issuer type, seniority, issue size) and draws noise whose sd grows with
  staleness (`synthetic.staleness_noise_mult`), the same shape as the interval's evidence scale
  (1 + 1/√(1+n) + 0.5·staleness/365, `src/conformal/intervals.py`). The model is therefore
  close to well specified on the sample, so its calibration, widths and errors are best-case
  figures. The two-day NSE check in §6 is the only real-data evidence and cannot be reproduced
  from the repo; a longer, shippable real-data validation is the next step.
* **The own-last-trade route does not fire in `make run`.** The shipped sample has one row per
  bond, so no row has an earlier trade of its own and every output row is `method = model`.
  `python -m benchmarks.repeat_trades` builds SYNTHETIC repeat trades (1,000 bonds × 4 trades,
  5 days apart; a persistent bond effect that no feature explains plus a random walk) and
  evaluates them with `split.bond_policy: allow`. On the 609 held-out rows with an earlier own
  trade the route's MAE is 0.435 against 0.425 for the naive last price: it matches the naive
  rule while adding calibrated intervals (coverage .502/.790/.900/.943), and it is ~6× better
  than the model alone (2.713).
* **The no-arbitrage bound needs yields ≥ 0.** Only then is every discount factor ≤ 1, so that
  no price exceeds face plus all remaining coupons, undiscounted. The −2 % lower end of
  `pricing.yield_bounds` exists only for solver robustness (it gives the bisection a bracket
  slightly below zero); it is not a view that negative yields are plausible. Below zero the
  bound fails (5 % annual coupon, 10 years: cap 150, price 163.4 at −1 % and 178.4 at −2 %), so
  an output whose yield falls under 0 could exceed it. None does on the sample: every point and
  bound sits at least 2.06 below its cap.
