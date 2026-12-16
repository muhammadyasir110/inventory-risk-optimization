"""v0.5: dependence-aware uncertainty for the iso-fill-rate comparisons (SIMULATED inventory).

Audit finding that motivates this script
----------------------------------------
The simulation units are Favorita *store x product-family* daily sales series (54 stores x 33 families,
1,621 active), not individual SKUs. v0.4 resampled these units i.i.d. That treats every series as
independent, but series of the same store share store-level shocks (traffic, local holidays, closures)
and series of the same family share family-level shocks across stores. The KPI window is also a single
148-day period, so the v0.4 interval conditions on this calendar and ignores temporal variability.

What is computed (no policy, level or simulation setting is changed)
-------------------------------------------------------------------
Per series and per weekly block of the KPI window (days 63..210; 21 blocks, the last has 8 days) the
simulator outputs sales, demand and on-hand inventory are summed. Each bootstrap replicate draws
non-negative integer weights and re-aggregates fill rate and average inventory per CSL grid point,
interpolates at the target fill rate and recomputes the relative reduction (pol vs ref share the same
weights). Schemes:
  iid            series resampled i.i.d. (reproduces v0.4 up to Monte Carlo error)
  store          stores resampled as clusters
  family         families resampled as clusters
  store_family   two-way "pigeonhole" bootstrap (Owen 2007): stores and families resampled
                 independently, series weight = w_store * w_family
  sf_week        two-way plus weekly blocks resampled independently (three-way product weights)
  sf_3week       as sf_week with non-overlapping 3-week blocks (7 blocks), sensitivity to the
                 within-block autocorrelation of inventory
For stochastic lead-time scenarios one lead-time seed is drawn per replicate. Percentile 95% intervals.
The product-weight (pigeonhole) bootstrap is known to be somewhat conservative; it is used here as the
reported interval because it does not assume independence along any of the three axes.
Outputs: reports/v05_dependence_bootstrap.csv, reports/runs/v05_bootstrap.json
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
FC = ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz"
z = np.load(FC, allow_pickle=False)
idx = np.load(ROOT / "data/active_sku_index.npy")
A, HIST, F = z["actual"][idx].astype(float), z["hist_actual"][idx].astype(float), z["F_xgb"][idx].astype(float)
ids = z["series_ids"][idx]
store_lab, fam_lab = zip(*(s.split("|", 1) for s in ids))
store_u, store_i = np.unique(store_lab, return_inverse=True)
fam_u, fam_i = np.unique(fam_lab, return_inverse=True)
S, T, _ = F.shape
D = A[:, :T]
COST = dict(holding_cost=0.01, order_cost=20.0, shortage_cost=1.0)
Q = order_quantity(HIST.mean(1), 20.0, 0.01)
# v0.3 grid extended at both ends so the target fill rate stays inside the achieved range in (almost)
# every replicate; dropping replicates where it does not would bias the interval (first v0.5 run:
# up to 43% undefined replicates for det3/fc_emp at 0.98). Interior grid points are unchanged.
CSL = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
W0 = 63
blk = np.minimum((np.arange(W0, T) - W0) // 7, 20)          # 21 weekly blocks
NB = int(blk.max()) + 1
blk3 = np.minimum(np.arange(NB) // 3, 6)                     # weekly block -> 3-week block (7)
SCEN = {"det3": ({3: 1.0}, [0], [("fc_normal", "static", False), ("fc_emp", "static", False)]),
        "unif1": ({2: 1 / 3, 3: 1 / 3, 4: 1 / 3}, list(range(10)),
                  [("fc_normal_lt", "static_lt", True), ("fc_emp_lt", "static_lt", True)]),
        "skew": ({3: 0.7, 5: 0.2, 7: 0.1}, list(range(10)),
                 [("fc_normal_lt", "static_lt", True), ("fc_emp_lt", "static_lt", True)])}
TARGETS = (0.98, 0.99)
B = 1000
SCHEMES = ["iid", "store", "family", "store_family", "sf_week", "sf_3week"]


def block_sums(pmf, policy, aware, seeds):
    """Array [n_seeds, n_csl, 3, S, NB] of (sales, demand, on_hand) sums per weekly block."""
    k, p = np.array(list(pmf)), np.array(list(pmf.values()))
    base = {"static": "static_lt", "fc_normal": "fc_normal_lt", "fc_emp": "fc_emp_lt"}
    out = np.zeros((len(seeds), len(CSL), 3, S, NB))
    for ci, c in enumerate(CSL):
        if aware:
            s = reorder_levels_lt(policy, c, k, p, HIST, F, A)
        else:
            s = reorder_levels_lt(base[policy], c, [float((k * p).sum())], [1.0], HIST, F, A)
        for si, sd in enumerate(seeds):
            r = simulate(D, s, Q, SimConfig(lead_time_pmf=pmf, warmup_days=W0, seed=sd, **COST))
            for j, x in enumerate((r.sales, r.demand, r.on_hand)):
                xw = x[:, W0:T]
                for b in range(NB):
                    out[si, ci, j, :, b] = xw[:, blk == b].sum(1)
    return out


def draw_weights(scheme, rng):
    """Return (series weights [S], block weights [NB])."""
    wt = np.ones(NB)
    if scheme == "iid":
        ws = np.bincount(rng.integers(0, S, S), minlength=S).astype(float)
        return ws, wt
    wst = np.bincount(rng.integers(0, len(store_u), len(store_u)), minlength=len(store_u)).astype(float)
    wfa = np.bincount(rng.integers(0, len(fam_u), len(fam_u)), minlength=len(fam_u)).astype(float)
    if scheme == "store":
        return wst[store_i], wt
    if scheme == "family":
        return wfa[fam_i], wt
    ws = wst[store_i] * wfa[fam_i]
    if scheme == "sf_week":
        wt = np.bincount(rng.integers(0, NB, NB), minlength=NB).astype(float)
    elif scheme == "sf_3week":
        w7 = np.bincount(rng.integers(0, 7, 7), minlength=7).astype(float)
        wt = w7[blk3]
    return ws, wt


def iso(pol, ref, seed_i, ws, wt, target):
    vals = []
    for arr in (pol, ref):
        a = arr[seed_i].dot(wt).dot(ws)
        fr, inv = a[:, 0] / a[:, 1], a[:, 2]
        if not (fr.min() <= target <= fr.max()):
            return np.nan
        o = np.argsort(fr)
        vals.append(np.interp(target, fr[o], inv[o]))
    return 1 - vals[0] / vals[1]


rows = []
one_s, one_b = np.ones(S), np.ones(NB)
for scen, (pmf, seeds, pairs) in SCEN.items():
    cache = {}
    for pol, ref, aware in pairs:
        for name in (pol, ref):
            if name not in cache:
                cache[name] = block_sums(pmf, name, aware, seeds)
        print(scen, pol, round(time.time() - t0), "s", flush=True)
        for tgt in TARGETS:
            point = np.nanmean([iso(cache[pol], cache[ref], i, one_s, one_b, tgt) for i in range(len(seeds))])
            for scheme in SCHEMES:
                rng = np.random.default_rng([2027, SCHEMES.index(scheme), int(tgt * 1000), len(rows)])
                bs = np.array([iso(cache[pol], cache[ref], int(rng.integers(0, len(seeds))),
                                   *draw_weights(scheme, rng), tgt) for _ in range(B)])
                ok = bs[~np.isnan(bs)]
                rows.append({"scenario": scen, "policy": pol, "vs": ref, "fill_target": tgt, "scheme": scheme,
                             "point": point, "lo": np.quantile(ok, 0.025), "hi": np.quantile(ok, 0.975),
                             "boot_sd": ok.std(ddof=1), "share_positive": float((ok > 0).mean()),
                             "n_defined": int(len(ok)), "n_seeds": len(seeds)})
df = pd.DataFrame(rows).assign(data_origin="real demand; simulated inventory")
out = ROOT / "reports"
df.to_csv(out / "v05_dependence_bootstrap.csv", index=False)
(out / "runs/v05_bootstrap.json").write_text(json.dumps({
    "B": B, "rng": "default_rng([2027, scheme, target*1000, row])", "schemes": SCHEMES,
    "n_series": S, "n_stores": len(store_u), "n_families": len(fam_u), "n_week_blocks": NB,
    "kpi_window": [W0, T], "csl_grid": CSL, "runtime_s": round(time.time() - t0)}, indent=2))
print(df.drop(columns="data_origin").round(4).to_string())
