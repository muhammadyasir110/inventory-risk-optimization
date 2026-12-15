# Changelog

## v0.3.0 — 2026-12-15
### Added
- Lead-time distributions in the simulator (`lead_time_pmf`), drawn up front per (SKU, day) as common random numbers across policies.
- Lead-time-aware reorder rules `static_lt`, `fc_normal_lt` and `fc_emp_lt` (exact convolution of empirical errors with the lead-time pmf), plus periodic-review (R, S) order-up-to policies (`iro/experiment.py`).
- Matched comparison protocol: same target, iso-fill-rate and cost-optimal; 10 seeds; lead-time misspecification; shortage-cost sensitivity (`scripts/run_policies_v03.py`, `scripts/analyse_v03.py`).
- Risk study on four trajectories with a transparent heuristic baseline, spike analysis and an alert-triggered expedite decision-value test (`scripts/run_risk_v03.py`, `expedite_fn` hook in the simulator).
- KPIs: stockout frequency, expedite count and cost.
- Verified textbook citations in `docs/METHODS.md`.
- Tests for the lead-time pmf, common random numbers, periodic review, expediting, fractional lead time, LT-aware levels and the empirical convolution quantile (`tests/test_v03.py`).

### Changed
- A random lead time is now drawn for every (SKU, day), not only when an order is placed. With the same seed, v0.2 jitter results are therefore not bit-identical. The v0.2 outputs (`reports/policies_all.csv`, `reports/archive/RESULTS_v0.2.md`) are kept unchanged.

### Revised findings
- "Better forecasts give mixed cost results" (v0.2) came from a comparison at equal nominal target. At equal achieved fill rate, the XGBoost forecasts need less inventory and cost than seasonal-MA forecasts; see `reports/RESULTS.md` §7.

## v0.2.0 — 2026-12-15
S1–S6 experiments.

## v0.1.0 — 2026-12-14
Inventory formulas, simulator, risk dataset builder, tests.
