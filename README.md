# Explainable Predictive Inventory Risk and Optimization under Demand Uncertainty

**Status: work in progress — no results yet.** Demand inputs will be real (Favorita sales via the companion forecasting repository); **inventory states, orders, stockouts, costs and risk labels are simulated** and are labelled as such everywhere.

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
```
