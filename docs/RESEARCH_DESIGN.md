# Research Design — Explainable Predictive Inventory Risk and Optimization under Demand Uncertainty

Status: design v0.1 (2026-12-14), written before experiments.

> **Data provenance rule.** Public sales datasets contain no verified inventory balances or stockout records. In this project **demand inputs are real (Favorita sales, via Project 1)**, while **inventory states, orders, stockouts, lost sales, costs and risk labels are simulated** by `iro/simulator.py`. Every table and figure carries a "simulated" tag.

## 1. Research questions

- **RQ1 (policy value).** For a fixed cost structure, do forecast-aware and quantile-aware reorder rules reach a target cycle service level (CSL) at lower total cost than a classical history-based $(s,Q)$ rule?
- **RQ2 (trade-off frontier).** How do the cost–service frontiers (total cost vs. fill rate, traced by varying the target CSL) of the three policy families compare, and where do they cross?
- **RQ3 (value of forecast quality).** How sensitive are simulated cost and service to forecast error — i.e. does a lower WAPE in Project 1 translate into a lower inventory cost?
- **RQ4 (risk prediction).** Can a model using only information available at the end of day $t$ predict a simulated stockout in $t+1..t+k$ with useful PR-AUC and good calibration, and which inputs drive the risk (SHAP)?
- **RQ5 (robustness).** How do the conclusions change with lead time (mean and variability), shortage-to-holding cost ratio and demand class?

## 2. Inventory model

Per SKU (store × family series), daily periods, lost sales, continuous review approximated by end-of-day review with an $(s, nQ)$ rule.

Daily events: receive → demand/sales/lost → inventory position $IP_t = OH_t + \text{pipeline}_t$ → if $IP_t\le s_t$ order $nQ$, $n=\lfloor (s_t-IP_t)/Q\rfloor+1$ → costs $hOH_t + K\mathbb 1\{\text{order}\} + p\,\text{lost}_t$.

Configurable: initial inventory, lead time $L$ (mean, jitter), holding $h$, ordering $K$, shortage $p$, target CSL, demand input (real series, or a parametric distribution for controlled experiments).

### Policies

| Policy | Reorder level $s_t$ | $Q$ |
|---|---|---|
| Static (s,Q) | $\bar d L + z\,\hat\sigma_d\sqrt L$ from a training window | EOQ $\sqrt{2DK/H}$ |
| Forecast-aware | $\hat\mu^{L}_{t} + z\,\hat\sigma^{L}_{t}$ — lead-time point forecast + safety stock from **past-only** forecast errors | EOQ |
| Uncertainty-aware | $\hat q^{L}_{\tau,t}$, $\tau = $ target CSL, from Project 1 quantile model | EOQ |
| Fill-rate constrained | $k$ from $\sigma G(k)=(1-\beta)Q$ | EOQ |

$z=\Phi^{-1}(\text{CSL})$. Summing daily quantiles does not give the quantile of the sum; the lead-time quantile is therefore produced directly by a lead-time-aggregated quantile model (or by simulation from the daily predictive distribution), and the choice is reported.

## 3. Risk model

Label (simulated): $y_{i,t} = \mathbb 1\{\sum_{u=t+1}^{t+k}\text{lost}_{i,u}>0\}$, $k=7$.
Features at end of day $t$ only: on-hand, inventory position, pipeline, gap to reorder level, recent demand mean/std, days of cover, recent stockout share, forecast of $t+1..t+k$ and its uncertainty, lead time. Unit test perturbs the future and asserts features are unchanged.
Models: Logistic Regression (standardised), Random Forest, XGBoost; SHAP (TreeExplainer / LinearExplainer).
Split: chronological — train on early simulated days, validate on the next block, final test on the last block; SKUs also held out in a second protocol to test generalisation to unseen series.
Metrics: PR-AUC (primary, labels are imbalanced), ROC-AUC, F1 at a threshold chosen on validation, Brier score, reliability curve, expected calibration error.

## 4. Inventory KPIs

Fill rate $=\sum\text{sales}/\sum\text{demand}$; cycle service level = share of completed replenishment cycles with no lost sales; period service; stockout (lost) units; average on-hand; holding, ordering, shortage and total cost. Warm-up days are excluded.

## 5. Experiments

| ID | Experiment |
|---|---|
| S1 | Policy × target CSL ∈ {0.80, 0.90, 0.95, 0.98, 0.99} on the Project 1 test window |
| S2 | Cost-service frontiers per policy |
| S3 | Forecast-quality sweep: oracle, best model, baselines, noise-degraded forecasts |
| S4 | Lead time 1–14 days, jitter 0–3 |
| S5 | Cost ratio $p/h$ sweep |
| S6 | Risk models, ablation of forecast features, calibration |
| S7 | 5 seeds for every stochastic element |

## 6. Limitations known in advance

Sales are censored demand; a single-echelon, single-item model with no capacity, budget or shelf-life constraints; costs are assumptions, not Favorita's; risk labels inherit every simplification of the simulator, so risk-model performance says nothing about real stockouts until validated on observed inventory data.

## 7. Scope note

This repository is independent of the owner's separate, unpublished paper work: it uses no data, code or results from it.

## References (verified 2026-12-14)

- Syntetos, A. A., Boylan, J. E., & Croston, J. D. (2005). On the categorization of demand patterns. *JORS*, 56(5), 495–503.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.

Textbook results (EOQ, safety stock, normal loss function) will be cited to a standard inventory-management text once its edition and page numbers are verified.
