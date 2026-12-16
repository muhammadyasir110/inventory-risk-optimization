# Forecast interface v1 (Project 1 → Project 2)

File: `retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz`, produced by
`retail-demand-forecasting-xai/scripts/export_forecasts_for_inventory.py`. It is not committed: it is derived from Kaggle data, so it must be regenerated locally.

| Array | Shape | Meaning |
|---|---|---|
| `series_ids` | [S] | `store_nbr|family` |
| `dates` | [T] | origin dates 2016-12-31 … 2017-07-29; simulation day d = `dates[d]` |
| `actual` | [S, T+7] | real daily unit sales; `actual[:, d]` is the demand on simulation day d |
| `F_xgb` | [S, T, 7] | XGBoost forecast issued at the end of day d for days d+1 … d+7 |
| `F_sma` | [S, T, 7] | seasonal moving-average (4 weeks) forecast, same alignment |
| `hist_actual` | [S, 184] | real daily sales 2016-07-01 … 2016-12-31, used by static policies |
| `meta` | JSON | freeze date, model, runtime |

Guarantees: the XGBoost model is fitted only on targets ≤ 2016-12-31 and never refitted inside the window. Each forecast uses data ≤ its origin. The Project 1 final test window (2017-07-31 … 08-15) lies outside the simulation window.

Derived in `iro/experiment.py`, for lead time L:
- $\mu_d=\sum_{h=1}^{L}F_{d,h}$, $\mathrm{LTD}_d=\sum_{u=d+1}^{d+L}y_u$
- the error of origin d, $e_d=\mathrm{LTD}_d-\mu_d$, enters the uncertainty estimate only from day $d+L$ on (`realised_errors`).

## Disclosure: overlap with the forecasting project's final-test window
`actual` extends to 2017-08-05, i.e. 7 days past the last simulation day (2017-07-29), so that lead-time demand can be summed. The forecasting project's final test is 2017-07-31 … 2017-08-15. Consequences:
- Simulated inventory, policies and risk labels use demand only up to 2017-07-29 (`actual[:, :T]`). A forecast error enters a decision only once its lead-time window has been realised, i.e. by 2017-07-29.
- `scripts/cross_project.py` restricts lead-time accuracy and coverage to decision days whose windows end by 2017-07-30 (v0.4 change).
- The forecasting model used here was frozen at 2016-12-31, so no information from 2017 influenced its selection; the forecasting project's final test had already been evaluated (once) before this file was created.
