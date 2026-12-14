# Methods and data dictionary (simulated quantities)

## Policies implemented (iro/policies.py, iro/experiment.py)

| Name | Reorder level $s_t$ | Order quantity |
|---|---|---|
| `static` | $\bar d L + \Phi^{-1}(\text{CSL})\,\hat\sigma_d\sqrt L$, with $\bar d,\hat\sigma_d$ from 2016-H2 sales | EOQ $Q^*=\sqrt{2DK/H}$ from 2016-H2 mean |
| `fc_normal` | $\mu_t+\Phi^{-1}(\text{CSL})\,\hat\sigma^{e}_t$, where $\hat\sigma^{e}_t$ is the std of realised lead-time errors over the last 56 days | same EOQ |
| `fc_empirical` | $\mu_t+\hat Q_{\text{CSL}}(e)_t$, the empirical CSL-quantile of realised errors over the last 56 days (distribution-free, bias-correcting) | same EOQ |

Before 28 realised errors exist, both forecast policies fall back to the static safety stock. Design change vs v0.1: the "uncertainty-aware" policy uses the empirical error quantile instead of a separately trained lead-time quantile model, because the daily quantiles of Project 1 cannot be summed into a lead-time quantile.

## Cost assumptions (not Favorita's real costs)
Holding $h=0.01$ per unit per day, ordering $K=20$ per order, shortage $p=1$ per lost unit (so $p/h=100$). S5 varies $p$ over {0.25, 1, 4}.

## Simulated variables

| Variable | Definition |
|---|---|
| on_hand | end-of-day stock after sales |
| position | on_hand + outstanding orders, after ordering |
| sales | min(on_hand after receipts, demand) |
| lost | demand − sales (lost-sales model) |
| orders | units ordered that day ($nQ$) |
| fill_rate | Σ sales / Σ demand over the KPI window (days ≥ 63) |
| cycle_service_level | share of completed replenishment cycles with no lost sales |
| period_service | share of SKU-days with no lost sales |
| total_cost | $h\sum OH + K\cdot\#\text{orders} + p\sum\text{lost}$ |
| risk label y | 1 if any lost sale in days t+1 … t+7 |

## SKU scope
SKUs are "active" if they sold in 2016-H2 on at least 10% of days and sold at least once in the simulation window. The count is recorded in `reports/runs/policies.json`.

## References for the textbook formulas
The EOQ, normal safety-stock, reorder-point and standard-normal loss-function expressions are standard results in inventory theory. A specific textbook citation (edition and pages) will be added once verified.
