"""S1-S5: replenishment policies on REAL Favorita demand with SIMULATED inventory.

Input: ../retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz
       (or --forecasts PATH). Outputs reports/s*_*.csv and reports/runs/policies.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iro.experiment import order_quantity, reorder_levels  # noqa: E402
from iro.simulator import SimConfig, kpis, simulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--forecasts", default=str(ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz"))
a = ap.parse_args()
t0 = time.time()
z = np.load(a.forecasts, allow_pickle=False)
actual, hist = z["actual"].astype(float), z["hist_actual"].astype(float)
F_src = {"xgboost": z["F_xgb"].astype(float), "seasonal_ma": z["F_sma"].astype(float)}
S, T, _ = F_src["xgboost"].shape

# active SKUs: sold in the history window and in the simulation window
active = (hist.mean(1) > 0) & (actual[:, :T].sum(1) > 0) & ((hist > 0).mean(1) >= 0.1)
idx = np.where(active)[0]
actual, hist = actual[idx], hist[idx]
F_src = {k: v[idx] for k, v in F_src.items()}
F_src["oracle"] = np.stack([actual[:, 1 + h : T + 1 + h] for h in range(7)], axis=2)
rng = np.random.default_rng(0)
F_src["oracle_noise30"] = np.clip(F_src["oracle"] * (1 + rng.normal(0, 0.3, F_src["oracle"].shape)), 0, None)

BASE = dict(holding_cost=0.01, order_cost=20.0, shortage_cost=1.0)  # assumptions, see docs
WARM = 63
D = actual[:, :T]
Q = order_quantity(hist.mean(1), BASE["order_cost"], BASE["holding_cost"])


def run(policy, csl, L, src="xgboost", jitter=0, seed=42, costs=BASE):
    s = reorder_levels(policy, csl, L, hist, F_src[src], actual)
    cfg = SimConfig(lead_time_mean=L, lead_time_jitter=jitter, warmup_days=WARM, seed=seed, **costs)
    k = kpis(simulate(D, s, Q, cfg), cfg)
    return {k_: float(v) for k_, v in k.items()}


rows = []
# S1/S2: policies x CSL, L = 3, XGBoost forecasts
for csl in (0.80, 0.90, 0.95, 0.98, 0.99):
    for pol in ("static", "fc_normal", "fc_empirical"):
        rows.append({"exp": "S1", "policy": pol, "csl": csl, "L": 3, "source": "xgboost" if pol != "static" else "history", **run(pol, csl, 3)})
# S3: forecast quality at CSL 0.95
for src in ("seasonal_ma", "oracle", "oracle_noise30"):
    for pol in ("fc_normal", "fc_empirical"):
        rows.append({"exp": "S3", "policy": pol, "csl": 0.95, "L": 3, "source": src, **run(pol, 0.95, 3, src)})
# S4: lead time
for L in (1, 7):
    for pol in ("static", "fc_normal", "fc_empirical"):
        rows.append({"exp": "S4", "policy": pol, "csl": 0.95, "L": L, "source": "xgboost" if pol != "static" else "history", **run(pol, 0.95, L)})
# S4b: stochastic lead time, 5 seeds
for seed in range(5):
    for pol in ("static", "fc_normal", "fc_empirical"):
        rows.append({"exp": "S4_jitter", "policy": pol, "csl": 0.95, "L": 3, "seed": seed, "source": "xgboost" if pol != "static" else "history",
                     **run(pol, 0.95, 3, jitter=1, seed=seed)})
# S5: shortage / holding cost ratio
for p in (0.25, 4.0):
    for pol in ("static", "fc_normal", "fc_empirical"):
        rows.append({"exp": "S5", "policy": pol, "csl": 0.95, "L": 3, "shortage_cost": p, "source": "xgboost" if pol != "static" else "history",
                     **run(pol, 0.95, 3, costs={**BASE, "shortage_cost": p})})

res = pd.DataFrame(rows)
res["data_origin"] = "real demand, simulated inventory"
rep = ROOT / "reports"
(rep / "runs").mkdir(parents=True, exist_ok=True)
res.to_csv(rep / "policies_all.csv", index=False)
cols = ["policy", "csl", "fill_rate", "cycle_service_level", "stockout_units", "avg_inventory", "n_orders", "total_cost"]
print(res[res.exp == "S1"][cols].round(4).to_string(index=False))
print(res[res.exp != "S1"][["exp", "policy", "source", "L", "fill_rate", "cycle_service_level", "avg_inventory", "total_cost"]].round(4).to_string(index=False))
(rep / "runs/policies.json").write_text(json.dumps({
    "n_skus_total": int(S), "n_skus_active": int(len(idx)), "sim_days": int(T), "warmup_days": WARM,
    "costs": BASE, "order_qty": "EOQ from 2016-H2 mean demand", "runtime_s": round(time.time() - t0, 1),
    "forecast_meta": json.loads(str(z["meta"])),
}, indent=2))
np.save(ROOT / "data/active_sku_index.npy", idx)
