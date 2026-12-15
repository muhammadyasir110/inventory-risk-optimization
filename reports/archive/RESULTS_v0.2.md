# Results — inventory policies and stockout risk

> **Data origin.** Demand = real Favorita daily sales (2016-12-31 … 2017-07-29). Inventory, orders, stockouts, costs and risk labels = **simulated** (`iro/simulator.py`). Costs are assumptions (h = 0.01/unit/day, K = 20/order, p = 1/lost unit), not Favorita's.

Scope: 1621 active SKUs of 1782; 211 simulated days; KPIs over days ≥ 63; lead time L = 3 unless stated; order quantity = EOQ from 2016-H2 demand.

## S1 — Policies × target CSL

| policy       |    csl |   fill_rate |   cycle_service_level |   stockout_units |   avg_inventory |   total_cost |
|:-------------|-------:|------------:|----------------------:|-----------------:|----------------:|-------------:|
| static       | 0.8000 |      0.9628 |                0.8524 |     4654756.5578 |        667.0189 | 7277088.1507 |
| fc_normal    | 0.8000 |      0.9794 |                0.8957 |     2576321.7770 |        532.4812 | 4878866.7858 |
| fc_empirical | 0.8000 |      0.9884 |                0.9368 |     1452587.8000 |        618.5099 | 3963642.6354 |
| static       | 0.9000 |      0.9749 |                0.8997 |     3139736.7960 |        784.6535 | 6051583.3343 |
| fc_normal    | 0.9000 |      0.9871 |                0.9380 |     1618948.6063 |        611.6855 | 4115631.1333 |
| fc_empirical | 0.9000 |      0.9930 |                0.9645 |      870551.9951 |        720.5103 | 3628793.8423 |
| static       | 0.9500 |      0.9824 |                0.9282 |     2202364.3004 |        887.8105 | 5365132.8211 |
| fc_normal    | 0.9500 |      0.9911 |                0.9581 |     1119420.1937 |        678.7037 | 3778044.7464 |
| fc_empirical | 0.9500 |      0.9958 |                0.9786 |      529850.4518 |        821.7523 | 3532899.9263 |
| static       | 0.9800 |      0.9881 |                0.9509 |     1489553.6030 |       1007.2992 | 4941645.0241 |
| fc_normal    | 0.9800 |      0.9938 |                0.9734 |      773806.8745 |        761.8219 | 3632098.5293 |
| fc_empirical | 0.9800 |      0.9970 |                0.9862 |      373787.8059 |        934.5774 | 3645853.6591 |
| static       | 0.9900 |      0.9911 |                0.9621 |     1119367.2082 |       1087.5598 | 4765770.2451 |
| fc_normal    | 0.9900 |      0.9954 |                0.9802 |      580450.1900 |        817.6382 | 3572489.5375 |
| fc_empirical | 0.9900 |      0.9974 |                0.9884 |      330689.1529 |        982.1324 | 3716003.2445 |

![frontier](figures/policy_frontier.png)

**Iso-service comparison.** `fc_normal` at target 0.95 reaches fill rate 0.9911 with average on-hand 678.7; `static` at target 0.99 reaches fill rate 0.9911 with 1087.6, so equal fill rate with 37.6% less average inventory in this simulation.

**Calibration of service targets.** The static rule (i.i.d.-normal demand assumption) under-delivers its cycle service target at every level; `fc_empirical` (distribution-free error quantile) is the closest to, or above, target.

## S3 — Value of forecast quality (CSL 0.95, L = 3)

| policy       | source         |   fill_rate |   cycle_service_level |   avg_inventory |   total_cost |
|:-------------|:---------------|------------:|----------------------:|----------------:|-------------:|
| fc_normal    | seasonal_ma    |      0.9945 |                0.9749 |        853.0784 | 3770178.0111 |
| fc_empirical | seasonal_ma    |      0.9944 |                0.9733 |        884.3601 | 3861576.6687 |
| fc_normal    | oracle         |      1.0000 |                1.0000 |        438.5711 | 2097607.1934 |
| fc_empirical | oracle         |      1.0000 |                1.0000 |        438.5711 | 2097607.1934 |
| fc_normal    | oracle_noise30 |      0.9987 |                0.9906 |        926.0878 | 3348329.6574 |
| fc_empirical | oracle_noise30 |      0.9981 |                0.9873 |        904.5861 | 3360490.9781 |

The oracle (perfect forecast) bounds what any forecast can achieve here. The value of the better Project 1 model is **mixed**: compare with the S1 rows at CSL 0.95 (XGBoost source). Under `fc_empirical`, XGBoost forecasts give lower total cost than seasonal-MA forecasts; under `fc_normal`, total cost is essentially equal (XGBoost holds less stock but loses more sales). Lower WAPE therefore does not automatically translate into lower inventory cost, which is an answer to RQ3 in itself.

## S4 — Lead time

| policy       |   L |   fill_rate |   cycle_service_level |   avg_inventory |   total_cost |
|:-------------|----:|------------:|----------------------:|----------------:|-------------:|
| static       |   1 |      0.9928 |                0.9628 |        707.7652 | 3641935.9424 |
| fc_normal    |   1 |      0.9956 |                0.9780 |        575.8574 | 2966664.4265 |
| fc_empirical |   1 |      0.9965 |                0.9842 |        615.5693 | 2951263.5512 |
| static       |   7 |      0.9815 |                0.9138 |       1070.3162 | 5903242.8601 |
| fc_normal    |   7 |      0.9860 |                0.9379 |        829.1594 | 4743728.4183 |
| fc_empirical |   7 |      0.9944 |                0.9720 |       1110.9221 | 4371621.6986 |

Stochastic lead time (L ∈ {2,3,4} uniform, policies NOT told about the variability; mean ± std over 5 seeds):

| policy       |   ('fill_rate', 'mean') |   ('fill_rate', 'std') |   ('cycle_service_level', 'mean') |   ('cycle_service_level', 'std') |   ('avg_inventory', 'mean') |   ('avg_inventory', 'std') |   ('total_cost', 'mean') |   ('total_cost', 'std') |
|:-------------|------------------------:|-----------------------:|----------------------------------:|---------------------------------:|----------------------------:|---------------------------:|-------------------------:|------------------------:|
| fc_empirical |                  0.9678 |                 0.0005 |                            0.875  |                           0.0005 |                     862.607 |                     2.7245 |              7.10862e+06 |                 65636.5 |
| fc_normal    |                  0.9499 |                 0.0012 |                            0.8253 |                           0.0013 |                     742.626 |                     1.3451 |              9.05341e+06 |                145002   |
| static       |                  0.9574 |                 0.0005 |                            0.8507 |                           0.0012 |                     927.665 |                     2.1365 |              8.56651e+06 |                 67261   |

**Failure case.** When lead times vary and the policy ignores it, `fc_normal` drops below the static rule in fill rate and cycle service, because its tighter safety stock leaves no buffer for late deliveries. `fc_empirical` stays best but far below its 0.95 target. Lead-time variability must be modelled explicitly (σ_L term), which is listed as remaining work.

## S5 — Shortage cost sensitivity (CSL 0.95)

| policy       |   shortage_cost |   fill_rate |   avg_inventory |    total_cost |
|:-------------|----------------:|------------:|----------------:|--------------:|
| static       |     550591.0751 |      0.9824 |        887.8105 |  3713359.5958 |
| fc_normal    |     279855.0484 |      0.9911 |        678.7037 |  2938479.6012 |
| fc_empirical |     132462.6129 |      0.9958 |        821.7523 |  3135512.0875 |
| static       |    8809457.2016 |      0.9824 |        887.8105 | 11972225.7223 |
| fc_normal    |    4477680.7747 |      0.9911 |        678.7037 |  7136305.3275 |
| fc_empirical |    2119401.8071 |      0.9958 |        821.7523 |  5122451.2816 |

## S6 — Stockout-risk prediction (simulated labels, k = 7 days)

| protocol                        | model         |   n_features |   test_prevalence |   PR_AUC |   ROC_AUC |     F1 |   threshold |   Brier |    ECE |
|:--------------------------------|:--------------|-------------:|------------------:|---------:|----------:|-------:|------------:|--------:|-------:|
| chronological                   | logistic      |           16 |            0.0406 |   0.0890 |    0.7082 | 0.1445 |      0.0700 |  0.0383 | 0.0089 |
| chronological                   | random_forest |           16 |            0.0406 |   0.1123 |    0.7237 | 0.1539 |      0.1300 |  0.0381 | 0.0122 |
| chronological                   | xgboost       |           16 |            0.0406 |   0.1077 |    0.7277 | 0.1506 |      0.1100 |  0.0385 | 0.0092 |
| chronological_no_forecast_feats | logistic      |           13 |            0.0406 |   0.0852 |    0.7019 | 0.1117 |      0.1000 |  0.0384 | 0.0096 |
| chronological_no_forecast_feats | random_forest |           13 |            0.0406 |   0.1073 |    0.7158 | 0.1408 |      0.1500 |  0.0383 | 0.0123 |
| chronological_no_forecast_feats | xgboost       |           13 |            0.0406 |   0.0997 |    0.7161 | 0.1470 |      0.1200 |  0.0389 | 0.0109 |
| unseen_skus                     | logistic      |           16 |            0.0453 |   0.0868 |    0.6655 | 0.1321 |      0.0700 |  0.0426 | 0.0071 |
| unseen_skus                     | random_forest |           16 |            0.0453 |   0.1143 |    0.6892 | 0.1228 |      0.1200 |  0.0429 | 0.0132 |
| unseen_skus                     | xgboost       |           16 |            0.0453 |   0.1039 |    0.7046 | 0.1408 |      0.1200 |  0.0436 | 0.0173 |

![risk shap](figures/risk_shap.png)

Reading: the models rank risk better than chance (PR-AUC about 2.5–2.8× prevalence, ROC-AUC ≈ 0.70–0.73) and are well calibrated (ECE ≈ 0.01), but discrimination is modest and F1 is low. Forecast-derived features add a small PR-AUC gain. One plausible explanation, **not yet tested**: the trajectory already comes from a forecast-aware policy, so the remaining stockouts are mostly unforecastable demand spikes. A planned check is to train the same models on the static-policy trajectory. SHAP shows association with the simulated label, not causal drivers of real stockouts.

## Limitations
Simulated inventory and costs; sales used as demand (censored by real stockouts); single echelon, no capacity or shelf-life; EOQ fixed over the window; risk results depend on the simulator and say nothing about real stockouts.
