# External reproduction procedure (for an independent reviewer)

> All inventory quantities in this repository are **simulated**; only demand is real sales data.

**Status: independent validation has not been performed.** Every check so far was run by the author's side. This file is the package that lets a separate person, on a separate machine, verify the results. Agreement between their run and the committed reports is what counts as independent validation.

## 0. What you need
- Python 3.13 (the version used); 2+ CPU cores, about 8 GB RAM, about 3 GB of disk. The full pipeline takes several hours on 2 cores.
- A Kaggle account that has joined *Store Sales – Time Series Forecasting* (academic, non-commercial use); this project also needs the companion repository `retail-demand-forecasting-xai` cloned next to it and its pipeline run up to `scripts/export_forecasts_for_inventory.py`. The data is not in this repository and must not be redistributed.

## 1. Fresh environment and tests (about 10 minutes)
```bash
git clone <repository URL> && cd inventory-risk-optimization
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```
Expected: all tests pass. Tests that need Kaggle-derived files skip with a reason.

## 2. Inputs
Check that `../retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz` exists (built by the companion pipeline). Its provenance is the companion repository's data audit.

## 3. Re-run
```bash
python scripts/run_policies.py          # v0.2 (writes data/active_sku_index.npy)
python scripts/run_policies_v03.py && python scripts/analyse_v03.py
python scripts/run_risk_v03.py
python scripts/bootstrap_v04.py
python scripts/bootstrap_v05.py         # about 6 min on 2 cores
python scripts/risk_uncertainty_v05.py
python scripts/make_report_v03.py && python scripts/cross_project.py
```

## 4. Compare
```bash
python validation/recompute_headlines.py
```
This re-simulates selected grid points from scratch and recomputes the iso-fill comparisons with separate interpolation code. It also checks that every results table is labelled as simulated. The simulator is deterministic given its seeds, so inventory KPIs should match exactly. Values derived from the XGBoost forecast file can differ slightly if the companion pipeline was re-run with other library versions.

## 4b. Headline values to reproduce (from `docs/CLAIMS.md`; all simulated)
| Quantity | Expected | Tolerance |
|---|---|---|
| det3, fill 0.99, fc_normal vs static, inventory reduction | 37.86% | 1e-3 (exact if the forecast file is unchanged) |
| Its dependence-aware 95% interval (`sf_week`) | 25.8%–45.3% | ±1.5 points (Monte Carlo, B = 1000) |
| Lowest lower limit over the 8 variable-lead-time comparisons | 2.7% (> 0) | sign must agree |
| Share of the 12 comparisons whose `sf_week` interval excludes zero | 12 of 12 | exact |
| XGBoost-alert expediting lowers total cost | 1 of 4 trajectories | exact |

Please mark each claim in `docs/CLAIMS.md` as reproduced, not reproduced, or not checked.

## 5. What to report back
- Your environment (OS, CPU, `pip freeze`).
- The output of steps 1, 2 and 4.
- Every metric that differs by more than the stated tolerance.
- Any claim in `reports/RESULTS.md` you could not trace to a file.
