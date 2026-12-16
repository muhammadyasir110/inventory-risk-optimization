# Claims register — inventory-risk-optimization (v0.5.3, 2026-12-16)

**Every result in this repository is simulated evidence.** Demand is real (Favorita daily sales of 1,621 active store × product-family series, 2016-12-31…2017-07-29). Inventory, orders, lead times, stockouts, costs and risk labels are simulated or assumed. Nothing here is a measured business saving or a deployment result.

Classes: **Simulated (verified)** = simulation result regenerated and cross-checked by `validation/recompute_headlines.py` (author-side, not independent), with a dependence-aware uncertainty estimate · **Simulated (preliminary)** = executed, but without an uncertainty estimate or for one configuration only · **Pending** · **Withdrawn / superseded**.

Intervals resample stores and families as crossed clusters and weekly blocks of the KPI window (`reports/v05_dependence_bootstrap.csv`, scheme `sf_week`), with one lead-time seed per replicate where lead times are random.

| # | Claim | Class | Evidence |
|---|---|---|---|
| 1 | Deterministic 3-day lead time, equal achieved fill rate 0.99: the forecast-aware normal rule holds 37.9% less average inventory than the static (s, nQ) rule; 95% interval 25.8%–45.3% | Simulated (verified) | `v03_iso_fill_comparison.csv`, `v05_dependence_bootstrap.csv` |
| 2 | Same comparison at fill 0.98 and for the empirical-quantile rule: 36.6%–38.9% reductions, intervals within 24.8%–47.4% | Simulated (verified) | `v05_dependence_bootstrap.csv` |
| 3 | Variable lead times (U{2,3,4} and a right-skewed 3/5/7-day pmf), lead-time-aware rules vs lead-time-aware static rule at fill 0.98–0.99: reductions 13.4%–24.1%; all 8 intervals exclude zero (lowest lower limit 2.7%) | Simulated (verified) | `v05_dependence_bootstrap.csv` |
| 4 | The direction of all 12 comparisons (claims 1–3: 4 deterministic, 8 variable lead time) holds in both halves of the KPI window | Simulated (verified) | `v04_time_split_iso_fill.csv` |
| 5 | Forecast-aware rules that ignore lead-time variability cannot reach fill 0.98–0.99 under variable lead times; modelling lead-time uncertainty explicitly is needed for high service | Simulated (verified across 10 lead-time seeds) | `v03_iso_fill_comparison.csv`, `v03_achieved_csl.csv` |
| 6 | Total cost 20.1% lower for claim 1 | Simulated (preliminary): no bootstrap interval for cost; depends on assumed h = 0.01, K = 20, p = 1 | `v03_iso_fill_comparison.csv` |
| 7 | Lead-time misspecification: assuming a shorter lead time than the true one (e.g. det3 assumed, skewed true) drops fill rates of all lead-time-aware rules to about 0.86–0.89 (milder, 0.97–0.98, when U{1..5} is assumed to be U{2,3,4}); assuming a longer one raises inventory | Simulated (verified across seeds; no demand resampling) | `v03_misspecification.csv` |
| 8 | Stockout-risk classifiers (7-day label) beat the days-of-cover heuristic in PR-AUC on static-policy trajectories: XGBoost − heuristic +0.28 [0.16, 0.35] (det3) and +0.20 [0.11, 0.27] (unif1). On forecast-aware trajectories the gain is small and not established for XGBoost (det3 +0.016 [−0.012, 0.046]; unif1 +0.011 [−0.015, 0.042]) | Simulated (verified); intervals resample stores, families and test weeks | `v03_risk_models.csv`, `v05_risk_pr_auc_ci.csv` |
| 9 | Risk alerts have decision value via expediting | **Not supported in general** under the assumed expedite fee (40 = 2K): XGBoost-alert expediting lowered test-window total simulated cost in 1 of 4 trajectories (unif1 / static_lt, −1.7%; one run, no interval) and raised it in 3; the days-of-cover heuristic raised it in all 4 | `v03_risk_decision_value.csv`, `docs/CROSS_PROJECT.md` |
| 10 | v0.4 interval 34.7%–40.8% for claim 1 | **Withdrawn**: i.i.d. resampling of store × family series ignored store, family and temporal dependence | RESULTS §9 |
| 11 | v0.2 "37.6% less inventory" (unequal service targets) | **Superseded** by the iso-fill comparison (claim 1) | RESULTS §1 |
| 12 | Results with real inventory records, other retailers or item-level SKUs | **Pending / not studied** | — |
| 13 | Independent external reproduction | **Pending** | `validation/REPRODUCE.md` |
| 14 | Periodic review (R, S), fill 0.99: forecast-aware empirical rule holds 21.0% (det3) and 20.6% (unif1; seed CI 20.2–20.9%) less inventory than static (R, S); not reachable at fill 0.97–0.98 on the CSL grid | Simulated (preliminary): lead-time-seed interval only, no dependence-aware interval | `v03_iso_fill_comparison.csv` |

Terminology: code and tables say "SKU" for one simulated stock-keeping unit; each is a store × product-family aggregate, not an individual product.
