"""v0.3 policy experiments: lead-time uncertainty, matched comparisons, periodic review, seeds.

REAL demand (Favorita sales 2016-12-31..2017-07-29), SIMULATED inventory/lead times/costs.
The v0.2 outputs (reports/policies_all.csv) are kept unchanged; this script writes v03_* files.

Lead-time scenarios (assumed, not observed):
  det3  : L = 3
  unif1 : L ~ U{2,3,4}
  unif2 : L ~ U{1,...,5}
  skew  : P(3)=0.7, P(5)=0.2, P(7)=0.1 (mean 3.8, right-skewed delays)
Policies ((s, nQ), Q = EOQ from 2016-H2 demand, identical for all):
  static, fc_normal, fc_emp       : use the mean lead time only (sigma_L ignored)
  static_lt, fc_normal_lt, fc_emp_lt : include lead-time variability (iro.experiment.reorder_levels_lt)
  static_RS, fc_emp_RS            : periodic review R = 4, order-up-to over L+R = 7 (det3, unif1 only)
Common random numbers: within a seed, every policy faces the same lead-time draw per (SKU, day).
Seeds: 10 for every stochastic scenario. det3 is deterministic (1 run).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iro.experiment import order_quantity, order_up_to_levels, reorder_levels_lt  # noqa: E402
from iro.simulator import SimConfig, kpis, simulate  # noqa: E402

FC = ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz"
t0 = time.time()
z = np.load(FC, allow_pickle=False)
idx = np.load(ROOT / "data/active_sku_index.npy")
A, HIST = z["actual"][idx].astype(float), z["hist_actual"][idx].astype(float)
SRC = {"xgboost": z["F_xgb"][idx].astype(float), "seasonal_ma": z["F_sma"][idx].astype(float)}
T = SRC["xgboost"].shape[1]
D = A[:, :T]
COST = dict(holding_cost=0.01, order_cost=20.0, shortage_cost=1.0)
WARM, R = 63, 4
Q = order_quantity(HIST.mean(1), COST["order_cost"], COST["holding_cost"])
SCEN = {"det3": {3: 1.0}, "unif1": {2: 1 / 3, 3: 1 / 3, 4: 1 / 3}, "unif2": {i: 0.2 for i in range(1, 6)},
        "skew": {3: 0.7, 5: 0.2, 7: 0.1}}
CSL = [0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
SEEDS = list(range(10))
BASE = {"static": "static_lt", "fc_normal": "fc_normal_lt", "fc_emp": "fc_emp_lt"}


def levels(policy, csl, pmf, src="xgboost", assumed_pmf=None):
    """Return (kind, array). assumed_pmf = the distribution the POLICY believes (default: true one)."""
    pm = assumed_pmf or pmf
    k, p = np.array(list(pm)), np.array(list(pm.values()))
    if policy in BASE:  # sigma_L ignored: collapse to the mean lead time
        return "sQ", reorder_levels_lt(BASE[policy], csl, [float((k * p).sum())], [1.0], HIST, SRC[src], A)
    if policy.endswith("_lt"):
        return "sQ", reorder_levels_lt(policy, csl, k, p, HIST, SRC[src], A)
    return "RS", order_up_to_levels(policy, csl, 3, R, HIST, SRC[src], A)


def run(kind, lev, pmf, seed):
    cfg = SimConfig(lead_time_pmf=pmf, warmup_days=WARM, seed=seed, **COST)
    if kind == "sQ":
        r = simulate(D, lev, Q, cfg)
    else:
        r = simulate(D, lev[:, 0], Q, cfg, order_up_to=lev, review_period=R)
    k = kpis(r, cfg)
    w = slice(WARM, None)
    raw = {"sum_on_hand": float(r.on_hand[:, w].sum()), "lost_units": float(r.lost[:, w].sum())}
    return {**{a: float(b) for a, b in k.items()}, **raw}


rows = []
for scen, pmf in SCEN.items():
    seeds = [0] if scen == "det3" else SEEDS
    pols = ["static", "fc_normal", "fc_emp"] + ([] if scen == "det3" else ["static_lt", "fc_normal_lt", "fc_emp_lt"])
    if scen in ("det3", "unif1"):
        pols += ["static_RS", "fc_emp_RS"]
    for pol in pols:
        for c in CSL:
            kind, lev = levels(pol, c, pmf)
            for sd in seeds:
                rows.append({"exp": "grid", "scenario": scen, "policy": pol, "csl": c, "seed": sd, "source": "xgboost",
                             **run(kind, lev, pmf, sd)})
        print(scen, pol, round(time.time() - t0), "s", flush=True)

# forecast source under LT-aware empirical policy (forecast quality vs decision quality), unif1 + det3
for scen in ("det3", "unif1"):
    for src in ("seasonal_ma",):
        for pol in (("fc_emp", "fc_normal") if scen == "det3" else ("fc_emp_lt", "fc_normal_lt")):
            for c in CSL:
                kind, lev = levels(pol, c, SCEN[scen], src=src)
                for sd in ([0] if scen == "det3" else SEEDS):
                    rows.append({"exp": "grid", "scenario": scen, "policy": pol, "csl": c, "seed": sd, "source": src,
                                 **run(kind, lev, SCEN[scen], sd)})
# lead-time misspecification: policy believes one distribution, the truth is another (CSL 0.95)
for true_s, assumed_s in (("skew", "unif1"), ("unif2", "unif1"), ("unif1", "unif2"), ("skew", "det3")):
    for pol in ("static_lt", "fc_normal_lt", "fc_emp_lt"):
        kind, lev = levels(pol, 0.95, SCEN[true_s], assumed_pmf=SCEN[assumed_s])
        for sd in SEEDS:
            rows.append({"exp": "misspec", "scenario": true_s, "assumed": assumed_s, "policy": pol, "csl": 0.95,
                         "seed": sd, "source": "xgboost", **run(kind, lev, SCEN[true_s], sd)})
res = pd.DataFrame(rows)
res["data_origin"] = "real demand; simulated inventory, lead times and costs"
out = ROOT / "reports"
res.to_csv(out / "v03_policy_runs.csv", index=False)
(out / "runs/v03_policies.json").write_text(json.dumps({
    "scenarios": {k: {str(a): b for a, b in v.items()} for k, v in SCEN.items()}, "csl_grid": CSL, "seeds": SEEDS,
    "review_period": R, "costs": COST, "warmup_days": WARM, "n_skus": int(len(idx)), "n_runs": len(res),
    "runtime_s": round(time.time() - t0)}, indent=2))
print("runs", len(res), "time", round(time.time() - t0))
