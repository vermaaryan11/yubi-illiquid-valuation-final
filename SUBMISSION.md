# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Aryan Verma · **Institution & Roll:** Vellore Institute of Technology (VIT), Chennai | 23BCE1562 · **GitHub:** https://github.com/vermaaryan11/yubi-challenge- · **Target Commit:** the SHA on the submission form

## 1. Problem Definition
Price rarely-traded bonds: a point estimate plus nested 50/80/90/95% intervals that cover on *later, unseen* bonds, through regime shifts, and widen for data-poor bonds.

## 2. Solution Approach
1. One CSV of trades and bonds to price is validated (aliases, date order, units).
2. Comparables use other bonds' labels dated ≤ t; the market level uses strictly earlier days.
3. A bond traded ≤ 30 days ago carries its own spread to t (market move, pull to par).
4. Otherwise a matrix baseline feeds a boosted quantile model of the residual.
5. Mondrian CQR calibrates; ACI adapts α to realised misses; OOD bonds widen and flag `low`; fallback chain: last trade, model, baseline, wide band.

**Trade-offs:** spread target (monotone price), conformal over Bayesian (model-free guarantee), HGB over LightGBM (no native build). **Assumptions:** synthetic sample, dirty prices by default (`price_convention: clean` subtracts accrued), bullet bonds (`docs/TECHNICAL_NOTES.md`).

## 3. User Interface
Batch CLI (`--mode both|evaluate|predict`); bad input exits 2, no traceback.

## 4. System Architecture & Technical Approach
```mermaid
flowchart LR
 A[CSV]-->B[schema]-->C[PIT features]-->D[baseline]-->E[HGB quantiles]-->F[Mondrian CQR+ACI]-->G[OOD/fallback]
 C-->L[own last trade]-->G
```
* **Target:** s = y − mₜ (mₜ = recency-weighted median yield before t); price is a closed-form annuity, decreasing in yield.
* **CQR:** score = max(q̂ₗₒ−s, s−q̂ₕᵢ)/σ, σ growing with staleness and sparsity; q̂ = ⌈(n+1)(1−α)⌉-th score per rating×tenor segment (n < 30 ⇒ parent).
* **Last trade:** score = |s − s_prev|/√age on earlier repeat trades; < 30 pairs ⇒ the model's width, flagged `medium`.
* **ACI:** α ← α + γ(α* − miss rate) per date before t; γ = 0.01 from validation seeds.

## 5. Invariants, Concurrency & Edge Conditions
| Invariant | Tests |
|---|---|
| No look-ahead or own label, even indirectly (6/6 mutants killed) | `test_no_time_leakage` |
| Coverage within 3 s.e., per segment, finite-sample; ACI recovers after shifts | `test_coverage_within_tolerance`, `test_per_segment_coverage`, `test_conformal_finite_sample_guarantee`, `test_shift_adaptation` |
| Nesting; price ≤ undiscounted cash flows; sparse/stale/OOD ⇒ wider; worse rating or higher yield ⇒ lower price | `test_intervals_nested`, `test_prices_within_undiscounted_cashflows`, `test_width_grows_with_sparsity`, `test_rating_monotonicity`, `test_yield_price_monotonicity` |
| Byte-identical, row-order invariant; bad rows ⇒ finite fallback; levels and features from config | `test_deterministic`, `test_row_order_invariance`, `test_no_crash_on_bad_rows`, `test_config_driven`, `test_feature_list_is_config_driven` |

**Edge cases:** empty, one-bond, single-date, missing-column, all-NaN, unseen-category, duplicate, renamed-header and 10× inputs; 105 seeded tests.

## 6. Empirical Benchmarks & Performance Metrics
| Coverage | 50% | 80% | 90% | 95% |
|---|---|---|---|---|
| Synthetic hold-out (n=741) | .551 | .839 | .920 | .958 |
| 10 seeds | .505±.029 | .810±.023 | .908±.016 | .956±.007 |
| Shift: CQR → ACI | .381→.453 | .664→.757 | .794→.868 | .881→.934 |

* **Vs baseline:** MAE 41.4 vs 51.0 bp; bootstrap 95% CIs: 90% coverage .900–.939, MAE gain 0.32–0.62. Ten seeds: CRPS 1.07 vs 1.27, 90% width 10.2 vs 11.6.
* **Repeat trades** (synthetic; the sample has none, so `make run` never routes): MAE 0.435 ≈ naive last price 0.425, plus calibrated intervals (.900 at 90%); model alone 2.71, ~6× worse.
* **Real NSE trades** (not shipped): next-day MAE 2.23 → 0.70; bonds traded the day before 1.97 → 0.298, matching "same as yesterday"; carried intervals cover .903 at 90%.
* **Rate shock** −100/+100/+150 bp: +4.8/−4.4/−6.5% (duration 4.6).
* **Speed** (i5-13500H, 16 GB): 1,000 bonds ~1.5 s; 40k rows ~68 s.

## 7. Trade-Off Analysis & Scalability Limits
* **Calibration is best-case:** the synthetic generator shares the model's pricer and features (additive spread) and scales noise with staleness as the intervals do; real-data validation is next.
* Drift breaks exchangeability; ACI recovers most coverage but widens bands (10.5 → 13.1).
* `low` rows over-cover; the PIT puts 58% of prices above the median (the point lags drift).
* **Known limits:** one coupon frequency, a flat market level (no tenor curve), Actual/365.25 only; the cash-flow cap assumes yields ≥ 0 (−2% floor: solver robustness only).
* **10× bottlenecks:** nine HGB fits (threading 0.4–0.9×) and the rating projection; remedy: fewer quantiles, per-quantile processes.

## 8. AI Assistance Audit Log
Tool: **Claude Code (Claude Opus 5.5)**. Flaws:
1. Assumed `monotonic_cst` survives quantile loss; a test failed; fixed by projection.
2. Training-only calibration history: 50% bands covered 63%; fixed with walk-forward context.
3. Strictly-earlier features made single-date files all-fallback; fixed with leave-one-out same-day comparables.
4. An `np.unique(axis=0)` "speed-up" ran 0.6×; replaced by a bitmask.
5. A leakage mutant survived; test strengthened.
6. Passed a wrapper as a DataFrame, an error `guarded()` would have hidden; mypy caught it.
7. Its carry repriced clipped yields, losing to the naive rule on real data (0.53 vs 0.30); fixed by anchoring on the traded price.
