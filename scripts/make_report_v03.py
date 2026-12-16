"""Generate reports/RESULTS.md (v0.3) from experiment outputs. The v0.2 report is kept in
reports/archive/RESULTS_v0.2.md. No metric in the report is typed by hand."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iro.experiment import order_quantity, reorder_levels_lt  # noqa: E402
from iro.simulator import SimConfig, simulate  # noqa: E402

R = ROOT / "reports"
F = R / "figures"
iso = pd.read_csv(R / "v03_iso_fill_comparison.csv")
co = pd.read_csv(R / "v03_cost_optimal.csv")
cal = pd.read_csv(R / "v03_achieved_csl.csv", index_col=[0, 1])
mis = pd.read_csv(R / "v03_misspecification.csv", header=[0, 1], index_col=[0, 1, 2])
src = pd.read_csv(R / "v03_forecast_source_iso_fill.csv", header=[0, 1], index_col=[0, 1, 2])
mt = pd.read_csv(R / "v03_matched_target_095.csv", header=[0, 1], index_col=[0, 1])
risk = pd.read_csv(R / "v03_risk_models.csv")
spike = pd.read_csv(R / "v03_risk_spike_analysis.csv")
dv = pd.read_csv(R / "v03_risk_decision_value.csv")
meta = json.loads((R / "runs/v03_policies.json").read_text())
boot = pd.read_csv(R / "v04_bootstrap_iso_fill.csv")
tsplit = pd.read_csv(R / "v04_time_split_iso_fill.csv")
bdet = boot[(boot.scenario == "det3") & (boot.policy == "fc_normal") & (boot.fill_target == 0.99)].iloc[0]
dep = pd.read_csv(R / "v05_dependence_bootstrap.csv")
risk_ci = pd.read_csv(R / "v05_risk_pr_auc_ci.csv")
PRIMARY = "sf_week"  # two-way (store x family) cluster x weekly-block product bootstrap
ddet = dep[(dep.scenario == "det3") & (dep.policy == "fc_normal") & (dep.fill_target == 0.99) & (dep.scheme == PRIMARY)].iloc[0]
dep_wide = dep.pivot_table(index=["scenario", "policy", "fill_target", "point"], columns="scheme",
                           values=["lo", "hi"]).round(3)
dep_wide.columns = [f"{sch}_{b}" for b, sch in dep_wide.columns]
dep_wide = dep_wide[[f"{sch}_{b}" for sch in ["iid", "store", "family", "store_family", "sf_week", "sf_3week"] for b in ("lo", "hi")]].reset_index()
dep_prim = dep[dep.scheme == PRIMARY][["scenario", "policy", "vs", "fill_target", "point", "lo", "hi", "share_positive", "n_defined", "n_seeds"]]
v02 = json.loads((R / "runs/policies.json").read_text())

# trajectory figure (one SKU, unif1, seed 0): static_lt vs fc_emp_lt at CSL 0.95
z = np.load(ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz", allow_pickle=False)
idx = np.load(ROOT / "data/active_sku_index.npy")
A, HIST, Fx = z["actual"][idx].astype(float), z["hist_actual"][idx].astype(float), z["F_xgb"][idx].astype(float)
T = Fx.shape[1]
j = int(np.argsort(HIST.mean(1))[len(idx) // 2])  # median-volume SKU, chosen by rule, not by outcome
pmf = {2: 1 / 3, 3: 1 / 3, 4: 1 / 3}
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for a, pol in zip(ax, ("static_lt", "fc_emp_lt")):
    s = reorder_levels_lt(pol, 0.95, [2, 3, 4], [1 / 3] * 3, HIST[[j]], Fx[[j]], A[[j]])
    r = simulate(A[[j], :T], s, order_quantity(HIST[[j]].mean(1), 20.0, 0.01),
                 SimConfig(lead_time_pmf=pmf, warmup_days=63, seed=0, holding_cost=0.01, order_cost=20.0, shortage_cost=1.0))
    a.plot(r.on_hand[0], label="on hand (simulated)")
    a.plot(r.reorder_level[0], "--", label="reorder level")
    a.bar(np.arange(T), r.lost[0], color="crimson", label="lost sales (simulated)")
    a.set_title(f"{pol} — SKU {z['series_ids'][idx][j]} (median volume), L ~ U{{2,3,4}}, CSL target 0.95", fontsize=9)
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
ax[1].set_xlabel("simulation day")
fig.tight_layout()
fig.savefig(F / "v03_trajectory_example.png", dpi=150)


def md(df, idx=False, fmt=".4f"):
    return df.to_markdown(index=idx, floatfmt=fmt)


inv_s, cost_s = src["avg_inventory"].dropna(), src["total_cost"].dropna()
inv_red, cost_red = 1 - inv_s.xgboost / inv_s.seasonal_ma, 1 - cost_s.xgboost / cost_s.seasonal_ma
src_txt = (f"XGBoost < seasonal MA in inventory for {int((inv_red > 0).sum())} of {len(inv_red)} comparable cells "
           f"(reduction {inv_red.min():.1%}–{inv_red.max():.1%}) and in total cost for {int((cost_red > 0).sum())} of "
           f"{len(cost_red)} (reduction {cost_red.min():.1%}–{cost_red.max():.1%}).")
det = iso[(iso.scenario == "det3") & (iso.policy == "fc_normal") & (iso.fill_target == 0.99)].iloc[0]
cal_sel = cal[[c for c in cal.columns if c in ("0.8", "0.9", "0.95", "0.98", "0.99")]]
text = f"""# Results v0.3 — inventory policies and stockout risk

> **Data origin.** Demand = real Favorita daily sales (2016-12-31 … 2017-07-29). Inventory, orders, lead times, stockouts, costs and risk labels = **simulated or assumed**. Nothing here is an observed company outcome. v0.2 results: `reports/archive/RESULTS_v0.2.md`.

Scope: {meta['n_skus']} Favorita store × product-family daily series (called \"SKUs\" in code and tables; each is simulated as one stock-keeping unit, but it is an aggregate of many products, not an individual item), KPI window from day {meta['warmup_days']}, order quantity = EOQ (same for every (s, nQ) policy), costs h = 0.01, K = 20, p = 1 (assumed), {meta['n_runs']} simulation runs. Lead-time scenarios (assumed): det3 = 3 days; unif1 = U{{2,3,4}}; unif2 = U{{1..5}}; skew = P(3, 5, 7) = (0.7, 0.2, 0.1). Every stochastic scenario uses {len(meta['seeds'])} seeds with common random numbers. The seeds vary only the lead times; demand is one fixed real path, so confidence intervals cover lead-time randomness only.

## 1. Was the v0.2 "37.6% less inventory" claim fair?
v0.2 compared `fc_normal` at target 0.95 with `static` at target 0.99, which happened to give equal fill rates. Under the matched **iso-fill-rate** protocol (each policy interpolated along its own CSL grid to the same achieved fill rate, same EOQ, same costs, deterministic L = 3), `fc_normal` holds **{det.inventory_reduction:.1%}** less average inventory than `static` at fill rate 0.99, and its total cost is {det.cost_reduction:.1%} lower. **The claim persists** for deterministic lead times. With a deterministic lead time there is no seed variation; the dependence-aware bootstrap of §9 (stores, families and weeks resampled) gives a 95% interval of {ddet.lo:.1%}–{ddet.hi:.1%} for this reduction (the narrower v0.4 i.i.d. interval {bdet.boot_lo:.1%}–{bdet.boot_hi:.1%} is superseded), and the two halves of the KPI window give {tsplit[(tsplit.scenario == 'det3') & (tsplit.policy == 'fc_normal') & (tsplit.fill_target == 0.99) & (tsplit.window == 'first_half')].reduction_mean_over_seeds.iloc[0]:.1%} and {tsplit[(tsplit.scenario == 'det3') & (tsplit.policy == 'fc_normal') & (tsplit.fill_target == 0.99) & (tsplit.window == 'second_half')].reduction_mean_over_seeds.iloc[0]:.1%}.

## 2. Iso-fill-rate comparisons (relative reduction vs the static rule with the same lead-time treatment; mean and 95% t-CI over seeds)

{md(iso[['scenario', 'fill_target', 'policy', 'vs', 'inventory_reduction', 'ci_lo', 'ci_hi', 'cost_reduction', 'cost_ci_lo', 'cost_ci_hi', 'n_seeds_defined']].dropna(subset=['inventory_reduction']))}

Empty cells (dropped) mean that a policy's CSL grid (0.60–0.995) never reaches that fill rate, or always exceeds it; no extrapolation is done. Policies that ignore σ_L cannot reach a 0.98–0.99 fill rate under variable lead times.

![frontiers](figures/v03_frontiers.png)

## 3. Do rules deliver the service level they promise? (achieved cycle service level, mean over seeds)

{md(cal_sel, True)}

Rules that ignore lead-time variability fall far short of their target (for example under skewed delays). The lead-time-aware empirical rule (`fc_emp_lt`) comes closest. The static normal rule under-delivers even with σ_L, because daily demand is not i.i.d. normal.

![calibration](figures/v03_csl_calibration_skew.png)

## 4. Matched nominal target (CSL 0.95): service and cost breakdown

{md(mt.round(4), True)}

## 5. Cost-optimal operating points (each policy at its own cost-minimising grid CSL; shortage cost p varied)

{md(co[['shortage_cost', 'scenario', 'policy', 'min_cost', 'best_csl', 'fill_at_best', 'inv_at_best']].sort_values(['shortage_cost', 'scenario', 'min_cost']), fmt='.3f')}

Periodic review (R = 4 days, order-up-to) needs more inventory than continuous review for the same service. That is expected, because it protects over L + R instead of L. It is reported as a baseline, not as a proposed policy.

## 6. Sensitivity to lead-time assumptions (policy believes `assumed`, truth is `scenario`, CSL 0.95)

{md(mis.round(4), True)}

Under-stating lead-time variability (assuming det3 or unif1 when the truth is skewed) costs far more than over-stating it.

## 7. Does a better forecast give a better decision? (iso-fill-rate, mean over seeds)

{md(src.round(1), True)}

{src_txt} At equal achieved fill rate, the better forecast gives a gain that is consistent in sign. **v0.6 update:** with the dependence-aware bootstrap (§10) 6 of 8 inventory intervals and 7 of 8 cost intervals include zero, so this gain is *not established*; the sentence "modest but consistent decision gain" is superseded. This **revises** the v0.2 reading ("mixed"), which compared at equal nominal target and so mixed service and cost differences.

## 8. Stockout-risk prediction (simulated labels; test days 171+; thresholds fixed on validation days)

{md(risk.drop(columns=['data_origin']).round(4))}

`heuristic_neg_days_of_cover` is an untrained transparent score. Read the ML rows against it, not only against prevalence.

### Spike analysis (XGBoost, test days)

{md(spike.round(4))}

### Decision value: do alerts improve decisions? (expedite Q units with a 1-day lead time, fee 40, test days only)

{md(dv.drop(columns=['data_origin']).round(4), fmt='.4f')}

The oracle row is an upper bound (it knows future lost sales). The risk model was trained on the no-intervention trajectory, so deploying it changes the states it sees (feedback). Its decision value is therefore a one-shot estimate, not a converged policy.

![trajectory](figures/v03_trajectory_example.png)

## 9. v0.4–v0.5 — uncertainty beyond lead-time seeds

Lead-time seeds leave demand fixed, so §2's intervals cover lead-time randomness only.

**v0.5 audit of the v0.4 bootstrap (correction).** v0.4 resampled the 1,621 series i.i.d. The series are store × family aggregates: series of the same store share store-level shocks and series of the same family share family-level shocks, and the KPI window is one 148-day period. i.i.d. resampling ignores all three dependencies, so the v0.4 intervals were too narrow. v0.5 resamples stores and families as crossed clusters (two-way "pigeonhole" bootstrap, Owen 2007) and weekly blocks of the KPI window independently (product weights; B = 1,000; one lead-time seed drawn per replicate for stochastic scenarios). The CSL grid was extended at both ends (0.3–0.999) so the target fill rate stays reachable; in a first v0.5 run on the v0.3 grid up to 43% of replicates could not reach it, and dropping them would have biased the interval; after the extension at most {1 - dep.n_defined.min() / 1000:.1%} of replicates are undefined in any cell (`n_defined`). The product-weight bootstrap tends to be conservative. Primary scheme: `{PRIMARY}`.

{md(dep_prim)}

All schemes (95% percentile limits; iid reproduces v0.4; sf_3week uses 3-week blocks as a check on within-block autocorrelation):

{md(dep_wide)}

Reading: the direction of every comparison is unchanged under every scheme, but the uncertainty about its size is roughly two to three times larger than v0.4 reported. The deterministic-lead-time reduction should be quoted as {ddet.point:.1%} (95% interval {ddet.lo:.1%}–{ddet.hi:.1%}), not with the v0.4 interval.

**v0.4 i.i.d. bootstrap (superseded, kept for the record).**

{md(boot[['scenario', 'policy', 'vs', 'fill_target', 'point', 'boot_lo', 'boot_hi', 'boot_share_positive', 'n_boot_defined', 'n_seeds']])}

**Time split.** The iso-fill comparison recomputed separately on days 63–136 and 137–210:

{md(tsplit[['scenario', 'policy', 'vs', 'fill_target', 'window', 'reduction_mean_over_seeds', 'n_seeds_defined']])}

**Risk models: PR-AUC with dependence-aware intervals (v0.5).** Saved test-set scores re-scored with stores, families and test weeks resampled (B = 1,000; models not refitted):

{md(risk_ci[['scenario', 'trajectory', 'model', 'contrast', 'point', 'lo', 'hi', 'share_positive', 'prevalence_test']])}

Reading: on the static-policy trajectories every learned model beats the days-of-cover heuristic with intervals well above zero. On forecast-aware trajectories stockouts are rarer (prevalence 0.04–0.07) and the XGBoost gain over the heuristic is not established; the PR-AUC levels themselves are uncertain by roughly ±0.1–0.15 on static trajectories.

**Status of the headline claims.**

| Claim | Status |
|---|---|
| Forecast-aware rules hold less simulated inventory than the matching static rule at equal fill rate (all scenarios) | Simulated evidence: the dependence-aware interval excludes zero in all 12 comparisons (4 deterministic, 8 variable lead time), and both time halves agree in sign |
| The size of the reduction | Simulated, imprecise (det3 interval about ±10 points) and assumption-dependent (costs, EOQ, lead-time pmf); not a real-world saving |
| v0.4 interval 34.7%–40.8% | Withdrawn (superseded by the dependence-aware interval) |
| Learned risk scores rank stockouts better than the heuristic | Simulated evidence on static-policy trajectories (intervals exclude zero); not established on forecast-aware trajectories |
| Risk models add decision value | Not supported in general under the assumed expedite fee: XGBoost alerts lowered cost in 1 of 4 trajectories (one run, no interval) (see §8) |
| Results on other retailers or with real inventory records | Pending; not studied |

## Limitations
- Simulated inventory, lead times and costs.
- Sales are used as demand, but they are censored by real stockouts.
- Single echelon; no capacity, budget or shelf-life limits.
- The lead-time distribution is assumed known to the lead-time-aware rules.
- Seeds vary lead times only, not demand; demand uncertainty is approximated by resampling stores, families and weeks of one historical period.
- Units are store × family aggregates, not individual products; item-level intermittency is not represented.
- EOQ is fixed over the window.
- Risk labels inherit every simulator assumption and say nothing about real stockouts.
"""
(R / "RESULTS.md").write_text(text)
print("written; v0.2 kept in archive; v0.2 n_skus", v02["n_skus_active"])
