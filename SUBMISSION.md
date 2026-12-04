# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Aryan Verma · **Institution & Roll:** Vellore Institute of Technology (VIT), Chennai | 23BCE1562 · **GitHub:** https://github.com/vermaaryan11/yubi-challenge- · **Target Commit:** ⟦SHA⟧

## 1. Problem Definition
Price rarely-traded bonds: a point estimate plus nested 50/80/90/95% intervals that cover honestly on *later, unseen* bonds, even after regime shifts, and widen for unusual or data-poor bonds.

## 2. Solution Approach
1. One CSV of labelled trades plus bonds to price (blank `price`); `make run` writes predictions, metrics and a calibration plot.
2. Rows are validated (header aliases, date order, units detected). Comparables use other bonds' labels dated ≤ t, never the row's own; the market level uses strictly earlier days.
3. A matrix baseline (recency-weighted comparable spread) feeds a boosted quantile model of the residual.
4. Mondrian CQR calibrates and ACI adapts α to realised misses. OOD bonds widen and flag `low`. Rows fall back model → baseline → fallback.

**Trade-offs:** spread target (monotone price), conformal over Bayesian (model-free guarantee), HGB over LightGBM (no native build). **Assumptions:** synthetic data, dirty prices, bullet bonds (`docs/TECHNICAL_NOTES.md`).

## 3. User Interface
Batch CLI (`--mode both|evaluate|predict`); bad input exits 2, no traceback.

## 4. System Architecture & Technical Approach
```mermaid
flowchart LR
 A[CSV] --> B[schema] --> C[PIT features] --> D[baseline] --> E[HGB quantiles] --> F[Mondrian CQR+ACI] --> G[OOD/fallback]
```
* **Target:** s = y − mₜ (mₜ = recency-weighted median yield before t); price is a closed-form annuity, strictly decreasing in yield.
* **CQR:** score = max(q̂ₗₒ−s, s−q̂ₕᵢ)/σ, where σ grows with staleness and sparse comparables. q̂ is the ⌈(n+1)(1−α)⌉-th score per rating×tenor segment; segments with fewer than 30 scores use the parent, then global.
* **ACI:** α ← α + γ(α* − miss rate) per feedback date before t, with γ = 0.01 picked on validation seeds (`benchmarks/model_selection.py`).
* **Rating monotonicity:** quantile loss breaks `monotonic_cst`, so predictions are projected onto monotone functions.
* **Structures:** sliding windows, sorted segment scores, closed-form pricing.

## 5. Invariants, Concurrency & Edge Conditions
| Invariant | `tests/invariants/` test |
|---|---|
| No look-ahead; own label never used, even second-order (5/5 mutants killed) | `test_no_time_leakage` |
| Coverage within 3 s.e., per segment, finite-sample | `test_coverage_within_tolerance`, `test_per_segment_coverage`, `test_conformal_finite_sample_guarantee` |
| Shift ⇒ ACI recovers coverage | `test_shift_adaptation` |
| Nested bands, lo ≤ point ≤ hi | `test_intervals_nested` |
| Sparse, noisy or OOD ⇒ wider | `test_width_grows_with_sparsity` |
| Worse rating or higher yield ⇒ lower price | `test_rating_monotonicity`, `test_yield_price_monotonicity` |
| Byte-identical reruns; row-order invariance | `test_deterministic`, `test_row_order_invariance` |
| Finite positive prices; bad rows ⇒ fallback | `test_outputs_finite_positive`, `test_no_crash_on_bad_rows` |
| Config-driven, no sample literals | `test_config_driven` |

**Edge cases:** empty files, missing columns, one bond, single-date cross-sections, all-NaN columns, unseen categories, conflicting duplicates, renamed headers, unit changes, 10× input. 89 seeded tests (45–95 s).

## 6. Empirical Benchmarks & Performance Metrics
SYNTHETIC data; Windows 11, 16 logical CPUs, Python 3.11.4. No local Docker: GitHub Actions cold-builds the image, runs `make run`/`make test` and a fresh-clone check on every push.

| Coverage | 50% | 80% | 90% | 95% |
|---|---|---|---|---|
| Sample hold-out (n=741) | .551 | .839 | .920 | .958 |
| 10 seeds, mean±sd | .505±.029 | .810±.023 | .908±.016 | .956±.007 |
| Predict mode vs hidden truth (n=300) | .480 | .797 | .907 | .950 |
| Shift, plain CQR → ACI | .381→.453 | .664→.757 | .794→.868 | .881→.934 |

* **Model vs baseline (10 seeds):** MAE 2.18 vs 2.61, pinball 0.536 vs 0.634, CRPS 1.07 vs 1.27, 90% width 10.2 vs 11.6 at equal coverage. `shift_inflation`×1.3 reaches only .818.
* **Latency (loaded laptop):** 1 bond 0.50/1.25 s p50/p99; 1,000 bonds 1.39/1.55 s (718 bonds/s). 40k rows end to end in 58 s (69 s before optimisation). `make run` ≈ 12 s.
* **Hot spots, 40k rows:** yield solver 3.48 s → 0.20 s (17×); keys 8×; ratings 11×; OOD text 10×; comparables 2.8–4.5×.

## 7. Trade-Off Analysis & Scalability Limits
* Conformal validity needs exchangeability, and drift breaks it (plain CQR .803). ACI restores most coverage (.868), trading per-point validity and width (13.1 vs 10.5).
* OOD widening is conservative (`low` rows over-cover).
* **10× bottlenecks:** nine HGB fits (threading measured 0.4–0.9×) and the 13× rating projection. Remedies: fewer quantiles, per-quantile processes.
* Constraint changes are config-only (`--set`), e.g. 99% = one level plus two quantiles.

## 8. AI Assistance Audit Log
Tool: **Claude Code (Claude Opus 5.5)**. Flaws:
1. It assumed `monotonic_cst` survives quantile loss. A test failed; fixed by projection.
2. Training-only calibration history meant 50% bands covered 63%; fixed with walk-forward context.
3. Strictly-earlier features made single-date files all-fallback; fixed with leave-one-out same-day comparables.
4. An `np.unique(axis=0)` "speed-up" ran 0.6×; a bitmask replaced it.
5. A leakage mutant survived; test strengthened.
