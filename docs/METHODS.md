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

## v0.3 additions

### Lead-time uncertainty (lead time $L$ random, independent of demand; distribution assumed known to the policy)
Let $\bar L=\mathbb E[L]$, $\sigma_L^2=\operatorname{Var}(L)$ and $z=\Phi^{-1}(\text{CSL})$.

| Name | Reorder level $s_t$ |
|---|---|
| `static_lt` | $\bar d\bar L+z\sqrt{\bar L\hat\sigma_d^2+\bar d^2\sigma_L^2}$ (variance of a random sum of i.i.d. daily demands) |
| `fc_normal_lt` | $\mu_t+z\sqrt{\hat\sigma_{e,t}^2+\hat d_t^2\sigma_L^2}$, with $\hat d_t=\mu_t/\bar L$ |
| `fc_emp_lt` | $\mu_t+\hat Q_{\text{CSL}}\{e_i+\hat d_t(\ell-\bar L)\}$: the weighted empirical CSL-quantile over pairs (past realised error $e_i$, lead time $\ell\sim p_L$), an exact discrete convolution |

$\mu_t$ uses a fractional mean lead time: $\mu_t=\sum_{h\le\lfloor\bar L\rfloor}F_{t,h}+(\bar L-\lfloor\bar L\rfloor)F_{t,\lfloor\bar L\rfloor+1}$. Errors enter only once fully realised, i.e. from day $t+\lceil\bar L\rceil$.

### Periodic review (R, S)
Every $R=4$ days the order is $\max(S_t-IP_t,0)$, with protection interval $L+R$: `static_RS` uses $S=\bar d(L+R)+z\hat\sigma_d\sqrt{L+R}$; `fc_emp_RS` uses $S_t=\mu_t^{L+R}+\hat Q_{\text{CSL}}$ of past realised $(L+R)$-day errors. $L+R\le 7$ is required by the forecast horizon.

### Simulator changes
Lead times are drawn up front per (SKU, day) from the scenario pmf (common random numbers across policies), and an optional 1-day expedite with a fixed fee exists for the decision-value experiment. Orders may cross under random lead times. That is realistic for independent shipments, and it is the reason σ_L enters the formulas above only approximately.

### Matched comparison protocol
1. Same nominal target.
2. Iso-fill-rate interpolation of inventory and cost along each policy's own CSL frontier, with no extrapolation.
3. Each policy at its own cost-minimising CSL.

Same EOQ, same costs and the same lead-time draws (per seed) throughout.

## References
- Silver, E. A., Pyke, D. F., & Thomas, D. J. (2017). *Inventory and Production Management in Supply Chains* (4th ed.). CRC Press. ISBN 978-1-4665-5861-8. (EOQ, safety stock, (s, Q) and (R, S) systems, the normal loss function; cited at book level, page numbers not verified.)
- Axsäter, S. (2015). *Inventory Control* (3rd ed.). Springer, International Series in OR & MS vol. 225. doi:10.1007/978-3-319-15729-0. (Ch. 4 deterministic lot sizing; Ch. 5 reorder points.)
