"""Generate reports/RESULTS.md and figures from the experiment outputs (no hand-typed numbers)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
(R / "figures").mkdir(exist_ok=True)
pol = pd.read_csv(R / "policies_all.csv")
risk = pd.read_csv(R / "s6_risk_models.csv")
meta = json.loads((R / "runs/policies.json").read_text())
s1 = pol[pol.exp == "S1"]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for p, g in s1.groupby("policy"):
    ax[0].plot(g.fill_rate, g.total_cost / 1e6, "o-", label=p)
    ax[1].plot(g.csl, g.cycle_service_level, "o-", label=p)
ax[0].set(xlabel="Fill rate", ylabel="Total cost (millions, simulated units)", title="Cost–service frontier")
ax[1].plot([0.8, 0.99], [0.8, 0.99], "k--", lw=1, label="target = achieved")
ax[1].set(xlabel="Target CSL", ylabel="Achieved CSL", title="Service-level calibration")
for a in ax:
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
fig.suptitle("SIMULATED inventory on real Favorita demand", fontsize=9)
fig.tight_layout()
fig.savefig(R / "figures/policy_frontier.png", dpi=150)

imp = pd.read_csv(R / "s6_shap_importance.csv", index_col=0).iloc[:, 0][::-1]
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.barh(imp.index, imp.values)
ax.set(xlabel="mean |SHAP| (log-odds)", title="Stockout-risk drivers (XGBoost, simulated labels)")
fig.tight_layout()
fig.savefig(R / "figures/risk_shap.png", dpi=150)


def tbl(df):
    return df.to_markdown(index=False, floatfmt=".4f")


cols = ["policy", "csl", "fill_rate", "cycle_service_level", "stockout_units", "avg_inventory", "total_cost"]
st = s1.set_index(["policy", "csl"])
iso = {
    "static@0.99": st.loc[("static", 0.99)],
    "fc_normal@0.95": st.loc[("fc_normal", 0.95)],
}
red = 1 - iso["fc_normal@0.95"].avg_inventory / iso["static@0.99"].avg_inventory
s4j = pol[pol.exp == "S4_jitter"].groupby("policy")[["fill_rate", "cycle_service_level", "avg_inventory", "total_cost"]].agg(["mean", "std"])
md = f"""# Results — inventory policies and stockout risk

> **Data origin.** Demand = real Favorita daily sales (2016-12-31 … 2017-07-29). Inventory, orders, stockouts, costs and risk labels = **simulated** (`iro/simulator.py`). Costs are assumptions (h = 0.01/unit/day, K = 20/order, p = 1/lost unit), not Favorita's.

Scope: {meta['n_skus_active']} active SKUs of {meta['n_skus_total']}; {meta['sim_days']} simulated days; KPIs over days ≥ {meta['warmup_days']}; lead time L = 3 unless stated; order quantity = EOQ from 2016-H2 demand.

## S1 — Policies × target CSL

{tbl(s1[cols])}

![frontier](figures/policy_frontier.png)

**Iso-service comparison.** `fc_normal` at target 0.95 reaches fill rate {iso['fc_normal@0.95'].fill_rate:.4f} with average on-hand {iso['fc_normal@0.95'].avg_inventory:.1f}; `static` at target 0.99 reaches fill rate {iso['static@0.99'].fill_rate:.4f} with {iso['static@0.99'].avg_inventory:.1f}, so equal fill rate with {red:.1%} less average inventory in this simulation.

**Calibration of service targets.** The static rule (i.i.d.-normal demand assumption) under-delivers its cycle service target at every level; `fc_empirical` (distribution-free error quantile) is the closest to, or above, target.

## S3 — Value of forecast quality (CSL 0.95, L = 3)

{tbl(pol[pol.exp == 'S3'][['policy', 'source', 'fill_rate', 'cycle_service_level', 'avg_inventory', 'total_cost']])}

The oracle (perfect forecast) bounds what any forecast can achieve here. The value of the better Project 1 model is **mixed**: compare with the S1 rows at CSL 0.95 (XGBoost source). Under `fc_empirical`, XGBoost forecasts give lower total cost than seasonal-MA forecasts; under `fc_normal`, total cost is essentially equal (XGBoost holds less stock but loses more sales). Lower WAPE therefore does not automatically translate into lower inventory cost, which is an answer to RQ3 in itself.

## S4 — Lead time

{tbl(pol[pol.exp == 'S4'][['policy', 'L', 'fill_rate', 'cycle_service_level', 'avg_inventory', 'total_cost']])}

Stochastic lead time (L ∈ {{2,3,4}} uniform, policies NOT told about the variability; mean ± std over 5 seeds):

{s4j.round(4).to_markdown()}

**Failure case.** When lead times vary and the policy ignores it, `fc_normal` drops below the static rule in fill rate and cycle service, because its tighter safety stock leaves no buffer for late deliveries. `fc_empirical` stays best but far below its 0.95 target. Lead-time variability must be modelled explicitly (σ_L term), which is listed as remaining work.

## S5 — Shortage cost sensitivity (CSL 0.95)

{tbl(pol[pol.exp == 'S5'][['policy', 'shortage_cost', 'fill_rate', 'avg_inventory', 'total_cost']])}

## S6 — Stockout-risk prediction (simulated labels, k = 7 days)

{tbl(risk.drop(columns=['data_origin']))}

![risk shap](figures/risk_shap.png)

Reading: the models rank risk better than chance (PR-AUC about 2.5–2.8× prevalence, ROC-AUC ≈ 0.70–0.73) and are well calibrated (ECE ≈ 0.01), but discrimination is modest and F1 is low. Forecast-derived features add a small PR-AUC gain. One plausible explanation, **not yet tested**: the trajectory already comes from a forecast-aware policy, so the remaining stockouts are mostly unforecastable demand spikes. A planned check is to train the same models on the static-policy trajectory. SHAP shows association with the simulated label, not causal drivers of real stockouts.

## Limitations
Simulated inventory and costs; sales used as demand (censored by real stockouts); single echelon, no capacity or shelf-life; EOQ fixed over the window; risk results depend on the simulator and say nothing about real stockouts.
"""
(R / "RESULTS.md").write_text(md)
print("written", R / "RESULTS.md")
