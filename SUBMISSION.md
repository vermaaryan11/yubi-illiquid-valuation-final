# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

* **Candidate Name:** Aryan Verma
* **Institution & Roll Identifier:** Vellore Institute of Technology (VIT), Chennai | 23BCE1562
* **GitHub Repository Link:** https://github.com/vermaaryan11/yubi-illiquid-valuation
* **Target Commit Hash:** 211df14b05bf3de20c7341f2258f5c52d4fc8a0b

## 1. Problem Definition
Bonds trade rarely but must be marked daily. Estimate each bond's price plus nested 50/80/90/95% intervals that cover *later, unseen* trades, survive regime shifts and widen when evidence is thin, using only data dated ≤ t, never the bond's own price.

## 2. Solution Approach with Use Case
**Use case:** an analyst marks 300 untraded bonds for NAV.
1. Export one CSV of trades and bonds to price (aliased headers like `isin`, `px` and bad rows accepted).
2. Run `make run` (offline Docker).
3. Read `predictions.csv`: price, four nested bands, `method`, `confidence_flag`.
4. Check `metrics.json`/`calibration.png`: did bands cover the newest held-out trades?
5. Retune code-free: `--set uncertainty.ood_widen_factor=3`.

**Trade-offs:** spread target (price monotone in yield); conformal over Bayesian (distribution-free, no prior); HGB over LightGBM (no native build); nesting by clipping (coverage only rises; some bounds coincide).

## 3. User Interface Design
Batch CLI: `python -m src.cli run --input F --out D [--mode both|evaluate|predict] [--set k=v]`. Outputs: CSV, JSON, PNG, console summary. Bad input exits 2, no traceback.

## 4. System Architecture & Technical Approach
```mermaid
flowchart LR
 A[CSV]-->B[schema]-->C[PIT features]-->D[baseline]-->E[HGB quantiles]-->F[Mondrian CQR+ACI]-->G[OOD/fallback]
 C-->L[own last trade]-->G
```
* **Formulation:** s = y − mₜ (mₜ = recency-weighted median yield before t); price is a closed-form annuity, decreasing in yield.
* **CQR:** score = max(q̂ₗₒ−s, s−q̂ₕᵢ)/σ, σ growing with staleness and sparsity; q̂ = ⌈(n+1)(1−α)⌉-th score per rating×tenor segment (n < 30 ⇒ parent).
* **Last trade:** score = |s − s_prev|/√age on earlier repeat trades; < 30 pairs ⇒ model width, flagged `medium`.
* **ACI:** α ← α + γ(α* − miss rate) per date before t; γ = 0.01.
* **Structures:** sorted per-segment histories; `searchsorted` + `sliding_window_view` fetch each row's 50 latest comparables in one O(n log n) pass (6.1× a loop); `merge_asof` finds own trades; annuity-formula bisection solves yields (17× summing cash flows); kNN scores OOD. Histogram-binned HGB fits nine quantiles in 2.9 s on CPU.

## 5. Invariants, Concurrency & Edge Conditions
* **No look-ahead or own label**, even indirectly: `test_no_time_leakage` kills 6/6 planted leaks.
* **Coverage** within 3 s.e., per segment; ACI recovers after shifts.
* **Financial math:** bullet bonds, Actual/365.25; dirty by default (`clean` subtracts accrued); price ≤ undiscounted cash flows for yields ≥ 0; yields bounded [−2%, 100%].
* **Monotone and nested:** worse rating or higher yield ⇒ lower price; sparse/stale/OOD ⇒ wider; bands nested.
* **Concurrency:** single-process batch, no shared mutable state; fixed seeds and 2 pinned threads ⇒ byte-identical, row-order-invariant reruns.

**Edge/adversarial cases:** empty, one-bond, single-date, missing-column, all-NaN, unseen-category, duplicate, renamed-header and 10× inputs (< 90 s bound); 105 seeded tests.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Docker `python:3.11.9-slim` (digest-pinned), hashed lock, 2 threads, `PYTHONHASHSEED=0`; i5-13500H, 16 GB. **Data:** SYNTHETIC, 4,000 rows (300 to price), newest 741 labelled held out; seeds 100–109; shift raises spreads and noise ×1.6 in the newest 20%. **Baseline:** matrix pricing (median comparable spread by rating × tenor × sector).

|Coverage|50%|80%|90%|95%|
|---|---|---|---|---|
|Hold-out (n=741)|.551|.839|.920|.958|
|10 seeds|.505±.029|.810±.023|.908±.016|.956±.007|
|Shift: CQR→ACI|.381→.453|.664→.757|.794→.868|.881→.934|

* **Vs baseline:** MAE 41.4 vs 51.0 bp (bootstrap 95% CI of gain 0.32–0.62; 90% coverage .900–.939). Ten seeds: CRPS 1.07 vs 1.27, 90% width 10.2 vs 11.6.
* **Repeat trades** (synthetic): MAE 0.435 ≈ naive last price 0.425, plus calibrated bands (.900 at 90%); model alone 2.71.
* **Real NSE trades** (not shipped): next-day MAE 2.23 → 0.70; repeat bonds 1.97 → 0.298 (= naive).
* **Latency:** 1,000-bond batch p50 1.47 s, p99 1.57 s (680 bonds/s).
* **Rate shock** −100/+100/+150 bp: +4.8/−4.4/−6.5%. Calibration curves: `calibration.png`.
* Non-Docker (Windows) runs: same coverage and MAE; mean widths within 0.4%.

## 7. Trade-Off Analysis & Scalability Limits
* **Best case:** synthetic data share the model's pricer and features; real-data validation is next.
* **Space vs speed:** an n×50 comparables window (O(n·w) memory) keeps lookups vectorised. **Flexibility vs speed:** Python, all thresholds in one validated YAML.
* Drift breaks exchangeability: ACI restores coverage but widens bands (10.5 → 13.1); 58% of prices land above the predicted median.
* **Limits:** one coupon frequency, flat market level.
* **10× bottleneck (40k rows, 67.8 s):** nine quantile models: calibration scoring 21.1 s, fits 13.5 s, predictions 11.6 s. Remedy: a process per quantile (threads: 0.4–0.9×, GIL), sharding by rating.

## 8. AI Assistance Audit Log
Tool: **Claude Code (Claude Opus 5.5)**. Flaws, diagnosis, fix:
1. Assumed `monotonic_cst` survives quantile loss; a monotonicity test failed; fixed by projection.
2. Calibrated on training-era history: 50% bands covered 63%; fixed with walk-forward context.
3. Carry repriced clipped yields, losing to the naive rule on real data (0.53 vs 0.30); fixed by anchoring on the traded price.
