# Changelog

## v0.6.0 — 2026-12-16 (statistical strengthening)
- New `scripts/bootstrap_v06.py`: dependence-aware (store × family × week) intervals for total simulated cost and for the XGBoost-vs-seasonal-MA forecast-source contrast. Output `reports/v06_cost_and_source_bootstrap.csv`, RESULTS §10.
- Claim 6 (cost 20.1%) upgraded from preliminary to verified: 95% interval 12.4%–25.8%; all 12 cost intervals exclude zero (under the assumed cost parameters only).
- Claim 15 added: the forecast-source gain (2.3%–12.8% inventory) is **not established**; most intervals include zero. The v0.3 reading "modest but consistent decision gain" is superseded (claim 16).
- Validation extended to 158 checks; tests extended to 44 (cost decomposition and v0.6 table).
- Release tag v0.5.5 published on GitHub (owner-authorised web release, 2026-12-16).

## v0.5.5 — 2026-12-16 (rights correction)
- **Licence corrected at the owner's instruction.** The MIT `LICENSE` file is removed from the current tree; the owner's position is *publicly viewable — all rights reserved — no general reuse permission granted* (`NOTICE.md`). The README rights section and `CITATION.cff` were updated accordingly.
- The MIT licence file was introduced in commit `145e660` (15 December 2026) without an explicit licence choice by the owner, and it is present in every later commit up to v0.5.4. Those commits remain in the public history (no history rewrite, no force push). This change applies from this commit onward and does not claim to withdraw permissions already granted under the MIT licence for copies of earlier versions.
- The v0.5.4 entry below ("MIT for the code only") is superseded by this entry and kept as a record.
- No research code, results, findings or titles changed.
- Version identifiers synchronised to v0.5.5 (README, CLAIMS, COMPLETION_GATES, CITATION `version: 0.5.5`).

## v0.5.4 — 2026-12-16
- Repository made **public** (owner-authorised) after the full-history audit; public access verified from an unauthenticated session. Release tags remain local (tag push refused by the publishing session's network policy).
- Licence decision recorded: MIT for the code only (in place since 2026-12-15); data excluded.

## v0.5.3 — 2026-12-16
- README: results at a glance (copied from `docs/CLAIMS.md`), contribution statement, reviewer guide; licence clarified as covering code only (not data).
- Claims register extended (stress periods / periodic review and lead-time misspecification); status "complete within stated scope; independent validation pending".
- Prepared for public visibility after a full-history security and licensing audit (no credentials, private paths or Kaggle data in any commit).

## v0.5.2 — 2026-12-16
- Published to https://github.com/muhammadyasir110/inventory-risk-optimization as a **private** repository (branch `main`, full history). Tags are local only (tag push refused by the publishing session's network policy).
- Documentation synchronised with the published state (completion gate H; M5 described as pending).

## v0.5.0 — 2026-12-16
v0.4 was never released separately; its changes (below the v0.5 entries) ship in this release.
### Changed (correction)
- **The v0.4 SKU-bootstrap interval is withdrawn.** The simulated units are store × product-family series, not individual SKUs; resampling them i.i.d. ignored store, family and temporal dependence. `scripts/bootstrap_v05.py` resamples crossed store and family clusters and weekly blocks (plus five other schemes for comparison) on an extended CSL grid. Deterministic-lead-time headline: 37.9%, 95% interval 25.8%–45.3% (v0.4: 34.7%–40.8%). All 12 comparisons keep their direction.
- A first v0.5 run on the v0.3 CSL grid left up to 43% of replicates unable to reach the target fill rate; dropping them would bias the interval, so the grid was extended (0.3–0.999). Interior points and all point estimates are unchanged.
- Terminology: reports now state that a "SKU" is a store × family aggregate.
### Added
- Dependence-aware PR-AUC intervals for the risk models (`scripts/risk_uncertainty_v05.py`; `run_risk_v03.py` now also saves test-set scores to the unpublished `data/derived/`).
- `docs/CLAIMS.md`; v0.5 checks in `validation/recompute_headlines.py`.
### Git
- Commits before v0.5.0 carry the author e-mail `muhammadyasir110@users.noreply.github.com`; from v0.5.0 the owner's established author identity is used. History was not rewritten.

## v0.4.0 — not released separately (included in v0.5.0)
### Added
- SKU-bootstrap (B = 1000) and time-split uncertainty for the iso-fill comparisons (`scripts/bootstrap_v04.py`); report §9. (Interval superseded in v0.5.)
- `validation/`: `recompute_headlines.py` (78 author-side checks, including re-simulation from scratch), `REPRODUCE.md`, `MANIFEST_reports.json`.
- `docs/COMPLETION_GATES.md`; tests for invalid inputs, determinism and horizon guards (`tests/test_edge_cases.py`).
- `docs/FORECAST_INTERFACE.md`: disclosure that realised lead-time demand for the last decision days reaches into the forecasting project's final-test window; `cross_project.py` now evaluates only windows ending by 2017-07-30.

### Fixed
- `SimConfig` accepted negative costs and lead times below 1; it now raises.
- `kpis` accepted a warm-up covering the whole horizon (NaN KPIs); it now raises.
- `lead_time_sums` / `order_up_to_levels` silently truncated a protection interval longer than the forecast horizon. No reported result was affected (v0.3 used L + R = 7 = horizon); it now raises.
- `build_risk_dataset` now raises a clear error when no day has a full label window.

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
