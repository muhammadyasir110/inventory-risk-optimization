"""Analyse v03_policy_runs.csv: matched comparisons, frontiers, cost sensitivity, CIs. SIMULATED results.

Matched comparisons
  (a) matched target : same nominal CSL (0.95) for every policy.
  (b) iso-fill-rate  : average inventory / total cost interpolated along each policy's own CSL grid at
                       the same ACHIEVED fill rate (0.97, 0.98, 0.99), per seed; paired difference vs the
                       static rule of the same lead-time treatment, same seed (common random numbers).
  (c) cost-optimal   : each policy at its own cost-minimising grid CSL (same cost parameters).
Intervals: t-based 95% CI over seeds of paired differences (10 seeds; seeds share the demand path,
so the CI reflects lead-time randomness only, not demand uncertainty).
Cost sensitivity: total cost recomputed exactly from stored components for p in {0.25, 1, 4}.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

R = ROOT / "reports"
df = pd.read_csv(R / "v03_policy_runs.csv")
g = df[(df.exp == "grid") & (df.source == "xgboost")].copy()
H, K = 0.01, 20.0


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan, np.nan, np.nan)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return m, m - h, m + h


# (a) matched nominal target
a = g[g.csl == 0.95].groupby(["scenario", "policy"])[["fill_rate", "cycle_service_level", "stockout_frequency",
                                                     "stockout_units", "avg_inventory", "holding_cost", "ordering_cost",
                                                     "shortage_cost", "total_cost"]].agg(["mean", "std"])
a.round(4).to_csv(R / "v03_matched_target_095.csv")


# (b) iso-fill-rate
def interp_at(sub, target, col):
    s = sub.sort_values("fill_rate")
    fr = s.fill_rate.to_numpy()
    if target < fr.min() or target > fr.max():
        return np.nan
    return float(np.interp(target, fr, s[col].to_numpy()))


iso = []
for (scen, pol, sd), sub in g.groupby(["scenario", "policy", "seed"]):
    for tgt in (0.97, 0.98, 0.99):
        iso.append({"scenario": scen, "policy": pol, "seed": sd, "fill_target": tgt,
                    "avg_inventory": interp_at(sub, tgt, "avg_inventory"), "total_cost": interp_at(sub, tgt, "total_cost"),
                    "csl_needed": interp_at(sub, tgt, "csl")})
iso = pd.DataFrame(iso)
iso.to_csv(R / "v03_iso_fill_runs.csv", index=False)
REF = {"fc_normal": "static", "fc_emp": "static", "fc_normal_lt": "static_lt", "fc_emp_lt": "static_lt",
       "static_lt": "static", "fc_emp_RS": "static_RS"}
rows = []
for (scen, tgt), sub in iso.groupby(["scenario", "fill_target"]):
    piv = sub.pivot(index="seed", columns="policy", values="avg_inventory")
    cpiv = sub.pivot(index="seed", columns="policy", values="total_cost")
    for pol, ref in REF.items():
        if pol in piv and ref in piv:
            rel = 1 - piv[pol] / piv[ref]
            m, lo, hi = ci(rel)
            cm, clo, chi = ci(1 - cpiv[pol] / cpiv[ref])
            rows.append({"scenario": scen, "fill_target": tgt, "policy": pol, "vs": ref,
                         "inventory_reduction": m, "ci_lo": lo, "ci_hi": hi,
                         "cost_reduction": cm, "cost_ci_lo": clo, "cost_ci_hi": chi,
                         "n_seeds_defined": int(rel.notna().sum())})
isot = pd.DataFrame(rows)
isot.round(4).to_csv(R / "v03_iso_fill_comparison.csv", index=False)

# (c) cost-optimal CSL per policy, with cost sensitivity in shortage cost p
co = []
for p in (0.25, 1.0, 4.0):
    gg = g.assign(total_cost_p=H * g.sum_on_hand + g.ordering_cost + p * g.lost_units)
    best = gg.loc[gg.groupby(["scenario", "policy", "seed"]).total_cost_p.idxmin()]
    s = best.groupby(["scenario", "policy"]).agg(min_cost=("total_cost_p", "mean"), min_cost_sd=("total_cost_p", "std"),
                                                 best_csl=("csl", "median"), fill_at_best=("fill_rate", "mean"),
                                                 inv_at_best=("avg_inventory", "mean"))
    co.append(s.assign(shortage_cost=p).reset_index())
co = pd.concat(co)
co.round(4).to_csv(R / "v03_cost_optimal.csv", index=False)

# service-target calibration: achieved CSL - target (does the rule deliver what it promises?)
cal = g.groupby(["scenario", "policy", "csl"]).cycle_service_level.mean().unstack("csl")
cal.round(4).to_csv(R / "v03_achieved_csl.csv")

# misspecification
mis = df[df.exp == "misspec"].groupby(["scenario", "assumed", "policy"])[["fill_rate", "cycle_service_level", "avg_inventory", "total_cost"]].agg(["mean", "std"])
mis.round(4).to_csv(R / "v03_misspecification.csv")

# forecast source (decision value of better forecasts)
src = df[(df.exp == "grid") & df.policy.isin(["fc_emp", "fc_normal", "fc_emp_lt", "fc_normal_lt"]) & df.scenario.isin(["det3", "unif1"])]
srct = []
for (scen, pol, source, sd), sub in src.groupby(["scenario", "policy", "source", "seed"]):
    for tgt in (0.97, 0.98, 0.99):
        srct.append({"scenario": scen, "policy": pol, "source": source, "seed": sd, "fill_target": tgt,
                     "avg_inventory": interp_at(sub, tgt, "avg_inventory"), "total_cost": interp_at(sub, tgt, "total_cost")})
srct = pd.DataFrame(srct).groupby(["scenario", "policy", "fill_target", "source"])[["avg_inventory", "total_cost"]].mean().unstack("source")
srct.round(2).to_csv(R / "v03_forecast_source_iso_fill.csv")

# figures
fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=False)
for ax, scen in zip(axes, ["det3", "unif1", "unif2", "skew"]):
    sub = g[g.scenario == scen].groupby(["policy", "csl"])[["fill_rate", "avg_inventory"]].mean().reset_index()
    for pol, s in sub.groupby("policy"):
        ax.plot(s.fill_rate, s.avg_inventory, "o-", ms=3, label=pol, lw=1.5 if pol.endswith("_lt") else 1,
                ls="-" if not pol.endswith("RS") else ":")
    ax.set(title=f"lead time: {scen}", xlabel="fill rate (simulated)", xlim=(0.9, 1.0))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("avg on-hand (simulated units)")
axes[-1].legend(fontsize=7)
fig.suptitle("Inventory–service frontiers, mean over 10 seeds (real demand, simulated inventory)", fontsize=10)
fig.tight_layout()
fig.savefig(R / "figures/v03_frontiers.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
c95 = g[g.csl.isin([0.8, 0.9, 0.95, 0.98, 0.99])]
for pol in ["static", "static_lt", "fc_normal", "fc_normal_lt", "fc_emp", "fc_emp_lt"]:
    s = c95[(c95.scenario == "skew") & (c95.policy == pol)].groupby("csl").cycle_service_level.mean()
    ax.plot(s.index, s.values, "o-", label=pol)
ax.plot([0.8, 0.99], [0.8, 0.99], "k--", lw=1)
ax.set(xlabel="target CSL", ylabel="achieved CSL", title="Service calibration under skewed lead times (simulated)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(R / "figures/v03_csl_calibration_skew.png", dpi=150)
print(isot.round(3).to_string())
print(co[co.shortage_cost == 1.0].round(3).to_string())
print(cal.round(3).to_string())
print(mis.round(3).to_string())
print(srct.round(1).to_string())
