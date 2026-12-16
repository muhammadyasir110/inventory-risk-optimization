"""Cross-project analysis: can better demand-uncertainty estimates improve inventory decisions?
Writes docs/CROSS_PROJECT.md from outputs of both repositories. Every statement is tagged:
[E] empirical on real sales, [S] simulated inventory outcome, [T] theoretical argument, [H] hypothesis."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT.parent / "retail-demand-forecasting-xai"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iro.experiment import lead_time_sums_frac, reorder_levels_lt  # noqa: E402

R2, R1 = ROOT / "reports", P1 / "reports"
z = np.load(P1 / "data/processed/inventory_forecasts.npz", allow_pickle=False)
idx = np.load(ROOT / "data/active_sku_index.npy")
A, HIST = z["actual"][idx].astype(float), z["hist_actual"][idx].astype(float)
Fx, Fs = z["F_xgb"][idx].astype(float), z["F_sma"][idx].astype(float)
# evaluation days whose 3-day lead-time window ends by 2017-07-30, so realised demand never reaches into
# the forecasting project's final-test window (2017-07-31 .. 08-15)
T_SIM = Fx.shape[1]
W = slice(63, T_SIM - 3)

# 1. forecast quality on the inventory window at lead-time level [E]
q = {}
for name, F in (("xgboost", Fx), ("seasonal_ma", Fs)):
    mu, ltd = lead_time_sums_frac(F, A, 3.0)
    e = (ltd - mu)[:, W]
    lvl = ltd[:, W].mean(1).sum()
    q[name] = {"LT3_WAPE": float(np.abs(e).sum() / np.abs(ltd[:, W]).sum()),
               "LT3_bias_share (+ = under-forecast)": float(e.sum() / ltd[:, W].sum()),
               "LT3_error_dispersion (sum of per-SKU error SD / sum of mean LT demand)": float(e.std(1).sum() / lvl),
               "LT3_error_IQR_scaled": float((np.quantile(e, 0.75, axis=1) - np.quantile(e, 0.25, axis=1)).sum() / lvl)}
qd = pd.DataFrame(q).T
wx, ws = qd.loc["xgboost", "LT3_WAPE"], qd.loc["seasonal_ma", "LT3_WAPE"]
dx, ds = qd.iloc[0, 2], qd.iloc[1, 2]
acc_txt = (f"On this window the frozen (2016-12-31) XGBoost model is {'more' if wx < ws else 'not more'} accurate than "
           f"seasonal MA at lead-time level by WAPE ({wx:.4f} vs {ws:.4f}), its forecasts are biased "
           f"{'low' if qd.iloc[0, 1] > 0 else 'high'} by {abs(qd.iloc[0, 1]):.1%} of demand, and its per-SKU error dispersion is "
           f"{'lower' if dx < ds else 'higher'} ({dx:.4f} vs {ds:.4f}).")
src = pd.read_csv(R2 / "v03_forecast_source_iso_fill.csv", header=[0, 1], index_col=[0, 1, 2])
inv, cost = src["avg_inventory"].dropna(), src["total_cost"].dropna()

# 2. calibration of the lead-time quantile vs achieved cycle service [E for coverage, S for CSL]
cal_rows = []
for pol in ("fc_normal_lt", "fc_emp_lt"):
    for c in (0.8, 0.9, 0.95, 0.98):
        s = reorder_levels_lt(pol, c, [3.0], [1.0], HIST, Fx, A)
        _, ltd = lead_time_sums_frac(Fx, A, 3.0)
        cov = float((ltd[:, W] <= s[:, W]).mean())
        cal_rows.append({"policy": pol.replace("_lt", ""), "target": c, "lead_time_quantile_coverage": cov})
cal = pd.DataFrame(cal_rows)
ach = pd.read_csv(R2 / "v03_achieved_csl.csv", index_col=[0, 1])
cal["achieved_CSL_sim"] = [float(ach.loc[("det3", p), str(t)]) for p, t in zip(cal.policy, cal.target)]

# 3. demand vs lead-time uncertainty [S]
runs = pd.read_csv(R2 / "v03_iso_fill_runs.csv")
lt = runs[(runs.policy == "fc_emp_lt") | ((runs.policy == "fc_emp") & (runs.scenario == "det3"))]
lt = lt[lt.fill_target == 0.98].groupby("scenario").avg_inventory.mean().reindex(["det3", "unif1", "unif2", "skew"])

# 4. when better forecasts do not help [S]
co = pd.read_csv(R2 / "v03_cost_optimal.csv")
co1 = co[co.shortage_cost == 1.0].set_index(["scenario", "policy"]).min_cost
naive = {s: {"static": co1.get((s, "static")), "fc_normal": co1.get((s, "fc_normal")), "fc_emp": co1.get((s, "fc_emp")),
             "static_lt": co1.get((s, "static_lt")), "fc_emp_lt": co1.get((s, "fc_emp_lt"))} for s in ("unif1", "unif2", "skew")}
naive = pd.DataFrame(naive).T
cmp_txt = []
for col in ("fc_normal", "fc_emp"):
    cheaper = [sc for sc in naive.index if naive.loc[sc, col] < naive.loc[sc, "static"]]
    dearer = [sc for sc in naive.index if naive.loc[sc, col] >= naive.loc[sc, "static"]]
    cmp_txt.append(f"`{col}` (σ_L ignored) is cheaper than `static` in {cheaper or 'no scenario'} and costlier in {dearer or 'no scenario'}")
best_lt = [sc for sc in naive.index if naive.loc[sc].idxmin() == "fc_emp_lt"]
lt_growth = (lt / lt.loc["det3"] - 1)
inv_gain = float((1 - inv.xgboost / inv.seasonal_ma).max())
e5 = json.loads((R1 / "e5_summary.json").read_text())["group_mean_abs_shap"]
p1_top = sorted(e5, key=e5.get, reverse=True)[:3]
s6 = pd.read_csv(R2 / "s6_shap_importance.csv", index_col=0).iloc[:, 0]
p2_top = list(s6.index[:3])

# 5. Project 1 calibration facts [E]
conf = pd.read_csv(R1 / "conformal_summary.csv", index_col=0)
risk = pd.read_csv(R2 / "v03_risk_models.csv")
dv = pd.read_csv(R2 / "v03_risk_decision_value.csv")
dvp = dv.pivot_table(index=["scenario", "trajectory"], columns="rule", values="total_cost")
dvp = (dvp.div(dvp["none"], axis=0) - 1).drop(columns="none")


def md(df, idx=True, fmt=".4f"):
    return df.to_markdown(index=idx, floatfmt=fmt)


text = f"""# Cross-project analysis — from demand uncertainty to inventory decisions

Central question: *can better estimates of demand uncertainty lead to better inventory decisions under realistic operational constraints?*

Tags: **[E]** empirical on real Favorita sales · **[S]** simulated inventory outcome (assumed costs and lead times) · **[T]** theoretical argument · **[H]** hypothesis, not tested here.
Generated by `inventory-risk-optimization/scripts/cross_project.py` from both repositories' outputs.

## 1. Forecast quality vs decision quality

Lead-time (3-day) forecast accuracy on decision days 63 … T−3 (lead-time windows ending by 2017-07-30) **[E]**:

{md(qd)}

**[E]** {acc_txt}

**[S]** Even so, at equal achieved fill rate the XGBoost source needs less inventory than seasonal MA in {int(((1 - inv.xgboost / inv.seasonal_ma) > 0).sum())}/{len(inv)} cells and less total cost in {int(((1 - cost.xgboost / cost.seasonal_ma) > 0).sum())}/{len(cost)} (point estimates; v0.6 dependence-aware intervals include zero in 6 of 8 inventory and 7 of 8 cost comparisons, so this difference is not established: `reports/v06_cost_and_source_bootstrap.csv`).

**[T]** This is consistent with how the rules work. A systematic bias is absorbed by the error-based safety term (the error quantile or SD includes it), so what drives the safety stock is the **spread** of lead-time errors, not their mean absolute size. **WAPE is therefore an imperfect proxy for decision value here.** **[H]** A model retrained inside the window (not done, to keep forecasts strictly ex ante) would reduce the bias; its effect on decisions is untested.

## 2. Calibration vs inventory performance

Coverage of the reorder level as a lead-time-demand quantile, i.e. P(realised 3-day demand ≤ s_t) **[E]**, against the simulated achieved cycle service level **[S]** (deterministic L = 3):

{md(cal, idx=False)}

**[E]** Mean absolute gap between target and lead-time-level coverage: `fc_emp` {(cal[cal.policy == 'fc_emp'].target - cal[cal.policy == 'fc_emp'].lead_time_quantile_coverage).abs().mean():.3f}, `fc_normal` {(cal[cal.policy == 'fc_normal'].target - cal[cal.policy == 'fc_normal'].lead_time_quantile_coverage).abs().mean():.3f}. The empirical rule is much better calibrated at the decision's aggregation level.

**[S]** Achieved cycle service is **not** equal to per-day lead-time coverage. It is higher at most targets, by {(cal.achieved_CSL_sim - cal.lead_time_quantile_coverage).min():.3f}–{(cal.achieved_CSL_sim - cal.lead_time_quantile_coverage).max():.3f}. A cycle fails only if demand over the lead time that follows a reorder exceeds the position at that moment, and with nQ ordering the position at reorder is often above s_t. So an under-covering rule can still meet a low CSL target. Lead-time coverage is an informative but not one-to-one guide to service.

**[T]** Marginal coverage of daily intervals (Project 1 conformal study: {conf.coverage.min():.3f}–{conf.coverage.max():.3f} across methods, nominal 0.80) does not imply lead-time coverage: daily errors are serially and cross-sectionally dependent, and sums of daily quantiles are not quantiles of the sum. A cycle stockout is a path event (inventory position vs cumulative demand over a random lead time), not a pointwise interval event.

## 3. Demand uncertainty vs lead-time uncertainty

Average on-hand inventory needed for a 0.98 fill rate by the best forecast-aware rule under each lead-time scenario **[S]**:

{md(lt.rename('avg_inventory_at_fill_0.98').to_frame(), fmt='.1f')}

**[S]** Relative to deterministic L = 3, the inventory needed rises by {', '.join(f"{k} {v:+.0%}" for k, v in lt_growth.drop('det3').items())}. The largest forecast-source gain in §1 is {inv_gain:.1%}, so in this setting **lead-time variability moves inventory needs far more than the choice of forecast model**. **[H]** This would likely matter more for longer or more variable supplier lead times.

## 4. When better forecasts do not improve decisions

Minimum total cost over each policy's CSL grid (p = 1) **[S]**:

{md(naive, fmt='.0f')}

**[S]**
- Under variable lead times: {cmp_txt[0]}; {cmp_txt[1]}.
- When a sharper demand forecast is combined with an uncertainty model that ignores lead-time variability, the result can be a less safe and more expensive decision than the static rule.
- With σ_L modelled, `fc_emp_lt` is the cheapest policy in {best_lt} of {list(naive.index)}.
- **The value of a better forecast is conditional on a correct model of the other uncertainty sources.**

## 5. Model explanations vs decision explanations

**[E]** Project 1 SHAP explains the forecast (top feature groups: {', '.join(p1_top)}). **[S]** The Project 2 risk SHAP explains a simulated stockout label (top features in the v0.2 risk model: {', '.join(p2_top)}). Neither explains the decision directly. The reorder level is transparent by construction: $s_t=\\mu_t+\\hat Q_{{\\text{{CSL}}}}(e)$, so a decision explanation is a two-term decomposition (expected lead-time demand + an uncertainty buffer), The app plots $s_t$ per SKU but does not yet display this split. **[T]** Attributing the decision to features would need explanations propagated through the decision rule; that was not done.

## 6. Predict-then-optimise vs forecast-aware policies, and risk alerts

All policies here are predict-then-optimise with a closed-form decision rule. No decision-focused or end-to-end training was attempted. **[H]** A decision-focused loss (pinball loss at the CSL quantile on lead-time sums) could shrink the gap between §1 accuracy gains and §2 service gains; it is untested here.

Stockout-risk models add information mainly when the base policy is naive **[S]**: XGBoost PR-AUC on the static trajectory vs the heuristic score: {risk[(risk.trajectory == 'static') & (risk.model == 'xgboost')].PR_AUC.iloc[0]:.3f} vs {risk[(risk.trajectory == 'static') & (risk.model.str.startswith('heuristic'))].PR_AUC.iloc[0]:.3f}; on the forecast-aware trajectory {risk[(risk.trajectory == 'fc_emp') & (risk.model == 'xgboost')].PR_AUC.iloc[0]:.3f} vs {risk[(risk.trajectory == 'fc_emp') & (risk.model.str.startswith('heuristic'))].PR_AUC.iloc[0]:.3f}. Relative change in test-window total cost from alert-triggered expediting:

{md(dvp, fmt='.4f')}

**[S]** With an expedite fee of 2K and p = 1, XGBoost-alert expediting lowers test-window total cost in {int((dvp['xgboost_alert'] < 0).sum())} of {len(dvp)} trajectories and the days-of-cover heuristic in {int((dvp['heuristic'] < 0).sum())} of {len(dvp)}. Even the perfect-foresight oracle changes cost by {dvp['oracle'].max():+.1%} to {dvp['oracle'].min():+.1%}. A good risk score is not automatically a valuable decision input; its value is bounded by the cost of the available action.

## 7. Contribution and limits (honest summary)
- **Contribution:** a reproducible, leakage-checked pipeline linking real-data forecasts to simulated replenishment. It gives an empirical demonstration, under stated assumptions, that (i) forecast-aware rules reduce inventory at equal service; (ii) the gain depends on modelling lead-time uncertainty; (iii) calibration must be at the decision's aggregation level; and (iv) a risk model's predictive quality does not imply decision value.
- **Not a contribution:** no new algorithm, and no real inventory or stockout data.
- **Limits:** costs and lead times are assumed; only lead times were varied across seeds; there is one retailer.
"""
(ROOT / "docs/CROSS_PROJECT.md").write_text(text)
print(text[:3000])
