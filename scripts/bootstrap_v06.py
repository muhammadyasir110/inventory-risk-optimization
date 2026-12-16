"""v0.6: dependence-aware intervals for (a) total-cost reductions and (b) the forecast-source contrast
(XGBoost vs seasonal moving-average forecasts). All outcomes are SIMULATED (real demand; simulated inventory,
lead times, stockouts and costs). Same design as bootstrap_v05.py.

Why: v0.5 gave intervals for inventory reductions only. The 20.1% total-cost reduction and the
"better forecaster needs less inventory" contrast (2-13%) were point estimates without uncertainty.

Design (unchanged from v0.5): per series and weekly block of the KPI window (days 63..210, 21 blocks) the
simulator outputs are summed; each replicate draws crossed store and family cluster weights and weekly block
weights (product weights; `sf_week`), plus one lead-time seed for stochastic scenarios; fill rate, average
inventory and total cost are re-aggregated per CSL grid point and interpolated at the target fill rate.
Total cost = holding_cost * on-hand + order_cost * number of orders + shortage_cost * lost units
(h = 0.01, K = 20, p = 1 as in v0.3; no expediting). An i.i.d. series bootstrap is reported for reference only.

Outputs: reports/v06_cost_and_source_bootstrap.csv, reports/runs/v06_bootstrap.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from iro.experiment import order_quantity, reorder_levels_lt  # noqa: E402
from iro.simulator import SimConfig, simulate  # noqa: E402

t0 = time.time()
z = np.load(ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz", allow_pickle=False)
idx = np.load(ROOT / "data/active_sku_index.npy")
A, HIST = z["actual"][idx].astype(float), z["hist_actual"][idx].astype(float)
SRC = {"xgboost": z["F_xgb"][idx].astype(float), "seasonal_ma": z["F_sma"][idx].astype(float)}
ids = z["series_ids"][idx]
store_u, store_i = np.unique([s.split("|", 1)[0] for s in ids], return_inverse=True)
fam_u, fam_i = np.unique([s.split("|", 1)[1] for s in ids], return_inverse=True)
S, T, _ = SRC["xgboost"].shape
D = A[:, :T]
H, K, P = 0.01, 20.0, 1.0
COST = dict(holding_cost=H, order_cost=K, shortage_cost=P)
Q = order_quantity(HIST.mean(1), K, H)
CSL = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
W0 = 63
blk = np.minimum((np.arange(W0, T) - W0) // 7, 20)
NB = int(blk.max()) + 1
SCEN = {"det3": ({3: 1.0}, [0]), "unif1": ({2: 1 / 3, 3: 1 / 3, 4: 1 / 3}, list(range(10))),
        "skew": ({3: 0.7, 5: 0.2, 7: 0.1}, list(range(10)))}
TARGETS = (0.98, 0.99)
B = 1000
BASE = {"static": "static_lt", "fc_normal": "fc_normal_lt", "fc_emp": "fc_emp_lt"}


def block_sums(pmf, policy, aware, seeds, src):
    """[n_seeds, n_csl, 5, S, NB]: sales, demand, on_hand, n_orders, lost per weekly block."""
    k, p = np.array(list(pmf)), np.array(list(pmf.values()))
    F = SRC[src]
    out = np.zeros((len(seeds), len(CSL), 5, S, NB))
    for ci, c in enumerate(CSL):
        if aware:
            s = reorder_levels_lt(policy, c, k, p, HIST, F, A)
        else:
            s = reorder_levels_lt(BASE[policy], c, [float((k * p).sum())], [1.0], HIST, F, A)
        for si, sd in enumerate(seeds):
            r = simulate(D, s, Q, SimConfig(lead_time_pmf=pmf, warmup_days=W0, seed=sd, **COST))
            for j, x in enumerate((r.sales, r.demand, r.on_hand, (r.orders > 0).astype(float), r.lost)):
                xw = x[:, W0:T]
                for b in range(NB):
                    out[si, ci, j, :, b] = xw[:, blk == b].sum(1)
    return out


def weights(scheme, rng):
    if scheme == "iid":
        return np.bincount(rng.integers(0, S, S), minlength=S).astype(float), np.ones(NB)
    wst = np.bincount(rng.integers(0, len(store_u), len(store_u)), minlength=len(store_u)).astype(float)
    wfa = np.bincount(rng.integers(0, len(fam_u), len(fam_u)), minlength=len(fam_u)).astype(float)
    wt = np.bincount(rng.integers(0, NB, NB), minlength=NB).astype(float)
    return wst[store_i] * wfa[fam_i], wt


def at_target(arr, si, ws, wt, target):
    """(inventory, total cost) interpolated at the target fill rate; None if the target is not reached."""
    a = arr[si].dot(wt).dot(ws)  # [n_csl, 5]
    fr = a[:, 0] / a[:, 1]
    inv = a[:, 2]
    cost = H * a[:, 2] + K * a[:, 3] + P * a[:, 4]
    if not (fr.min() <= target <= fr.max()):
        return None
    o = np.argsort(fr)
    return np.interp(target, fr[o], inv[o]), np.interp(target, fr[o], cost[o])


def contrast(pol, ref, seeds, target, scheme, rng_seed):
    def red(si, ws, wt):
        x, y = at_target(pol, si, ws, wt, target), at_target(ref, si, ws, wt, target)
        if x is None or y is None:
            return np.nan, np.nan
        return 1 - x[0] / y[0], 1 - x[1] / y[1]
    one_s, one_b = np.ones(S), np.ones(NB)
    pts = np.array([red(i, one_s, one_b) for i in range(len(seeds))])
    rng = np.random.default_rng(rng_seed)
    bs = np.array([red(int(rng.integers(0, len(seeds))), *weights(scheme, rng)) for _ in range(B)])
    ok = ~np.isnan(bs[:, 0])
    return pts, bs[ok], int(ok.sum())


rows = []
cache = {}


def get(scen, name, aware, src):
    key = (scen, name, src)
    if key not in cache:
        pmf, seeds = SCEN[scen]
        cache[key] = block_sums(pmf, name, aware, seeds, src)
    return cache[key]


jobs = []
# (a) policy comparisons (all on XGBoost forecasts), the 12 iso-fill comparisons of v0.5
for scen, pairs in (("det3", [("fc_normal", "static", False), ("fc_emp", "static", False)]),
                    ("unif1", [("fc_normal_lt", "static_lt", True), ("fc_emp_lt", "static_lt", True)]),
                    ("skew", [("fc_normal_lt", "static_lt", True), ("fc_emp_lt", "static_lt", True)])):
    for pol, ref, aware in pairs:
        jobs.append(("policy_vs_static", scen, pol, "xgboost", ref, "xgboost", aware))
# (b) forecast source: same policy with XGBoost vs seasonal-MA forecasts
for scen, pols, aware in (("det3", ("fc_normal", "fc_emp"), False), ("unif1", ("fc_normal_lt", "fc_emp_lt"), True)):
    for pol in pols:
        jobs.append(("xgboost_vs_seasonal_ma_forecasts", scen, pol, "xgboost", pol, "seasonal_ma", aware))

for j, (kind, scen, pol, src_p, ref, src_r, aware) in enumerate(jobs):
    a_p, a_r = get(scen, pol, aware, src_p), get(scen, ref, aware, src_r)
    print(kind, scen, pol, round(time.time() - t0), "s", flush=True)
    for tgt in TARGETS:
        for si_, scheme in enumerate(("sf_week", "iid")):
            pts, bs, nd = contrast(a_p, a_r, SCEN[scen][1], tgt, scheme, [2029, j, int(tgt * 1000), si_])
            if nd == 0:
                continue
            for m, name in ((0, "inventory_reduction"), (1, "cost_reduction")):
                rows.append({"contrast": kind, "scenario": scen, "policy": pol, "forecast": src_p,
                             "vs": f"{ref} ({src_r})", "fill_target": tgt, "metric": name, "scheme": scheme,
                             "point": float(np.nanmean(pts[:, m])), "lo": float(np.quantile(bs[:, m], 0.025)),
                             "hi": float(np.quantile(bs[:, m], 0.975)), "share_positive": float((bs[:, m] > 0).mean()),
                             "n_defined": nd, "n_seeds": len(SCEN[scen][1])})
df = pd.DataFrame(rows).assign(data_origin="real demand; simulated inventory, lead times, stockouts and costs")
df.to_csv(ROOT / "reports/v06_cost_and_source_bootstrap.csv", index=False)
(ROOT / "reports/runs/v06_bootstrap.json").write_text(json.dumps({
    "B": B, "schemes": ["sf_week (primary)", "iid (reference)"], "costs": {"h": H, "K": K, "p": P},
    "csl_grid": CSL, "kpi_window": [W0, T], "n_series": S, "runtime_s": round(time.time() - t0)}, indent=2))
print(df[df.scheme == "sf_week"].drop(columns=["data_origin"]).round(4).to_string())
