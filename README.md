# Explainable Predictive Inventory Risk and Optimization under Demand Uncertainty

**Status (2026-12-15):** S1–S6 done; results in [reports/RESULTS.md](reports/RESULTS.md). Demand inputs are real (Favorita sales, with forecasts from the companion repository); **inventory states, orders, stockouts, costs and risk labels are simulated**.

Headlines (simulated, 1,621 SKUs, 211 days, L = 3):
- Forecast-aware (s, nQ) at a 0.95 target matches the fill rate of the static rule at a 0.99 target (0.991) with 37.6% less average inventory.
- The static i.i.d.-normal rule falls short of its cycle-service target at every level.
- The value of the better forecast for cost is mixed: under the normal safety-stock rule, total cost equals the seasonal-MA forecast's.
- With variable lead times that the policy ignores, the forecast-aware normal rule falls below the static rule (failure case).
- Stockout risk (7-day label): XGBoost PR-AUC 0.108 at prevalence 0.041, ROC-AUC 0.73, well calibrated (ECE ≈ 0.01) but with low F1.

Implemented and unit-tested so far: EOQ, safety stock (CSL and fill-rate forms, demand and lead-time variability), reorder point, static and forecast-aware (s, nQ) reorder levels, a vectorised lost-sales daily simulator with KPI definitions, and a leakage-checked stockout-risk dataset builder.

- Research questions, model and policies: [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md)

## Layout
```
iro/policies.py           closed-form inventory quantities
iro/simulator.py          daily lost-sales simulator + KPIs (SIMULATED outputs)
iro/forecast_policies.py  reorder levels driven by Project 1 forecasts
iro/risk.py               stockout-risk features/labels (past-only features)
tests/                    invariants: balance identities, EOQ optimality, monotone service, leakage
```

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest
# after generating inventory_forecasts.npz in the forecasting repo:
python scripts/run_policies.py && python scripts/run_risk.py && python scripts/make_report.py
streamlit run app/streamlit_app.py
```
