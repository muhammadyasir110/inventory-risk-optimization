"""v0.4: uncertainty for the iso-fill-rate comparisons beyond lead-time seeds (SIMULATED inventory).

Why: in the deterministic lead-time scenario the v0.3 headline (fc_normal vs static at fill 0.99) is one
deterministic run with no confidence interval, and the 10 lead-time seeds of the other scenarios do not
vary demand. Two additional sources of variation are quantified here, without changing any policy:
  (1) SKU bootstrap: resample the 1,621 SKUs with replacement (B = 1000), re-aggregate fill rate and
      average inventory per CSL grid point, interpolate at the target fill rate, recompute the relative
      reduction. For stochastic scenarios one lead-time seed is drawn per bootstrap replicate as well.
      This answers: how much would the result move for a different SKU population like this one?
  (2) Time split: the KPI window (days 63-210) is split into two halves (63-136, 137-210) and the
      iso-fill comparison is recomputed in each, as a check of stability over time.
Percentile 95% intervals. Inputs as v0.3 (same EOQ, costs, levels, common random numbers).
Outputs: reports/v04_bootstrap_iso_fill.csv, reports/v04_time_split_iso_fill.csv, reports/runs/v04_bootstrap.json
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
S, T, _ = F.shape
D = A[:, :T]
COST = dict(holding_cost=0.01, order_cost=20.0, shortage_cost=1.0)
Q = order_quantity(HIST.mean(1), 20.0, 0.01)
CSL = [0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
WINDOWS = {"full": slice(63, T), "first_half": slice(63, 137), "second_half": slice(137, T)}
SCEN = {"det3": ({3: 1.0}, [0], [("fc_normal", "static", False), ("fc_emp", "static", False)]),
        "unif1": ({2: 1 / 3, 3: 1 / 3, 4: 1 / 3}, list(range(10)),
                  [("fc_normal_lt", "static_lt", True), ("fc_emp_lt", "static_lt", True)]),
        "skew": ({3: 0.7, 5: 0.2, 7: 0.1}, list(range(10)),
                 [("fc_normal_lt", "static_lt", True), ("fc_emp_lt", "static_lt", True)])}
TARGETS = (0.98, 0.99)
B = 1000
rng = np.random.default_rng(2026)


def per_sku_sums(pmf, policy, aware, seeds):
    """Return dict window -> array [n_seeds, n_csl, 3, S] of (sales, demand, on_hand_sum)."""
    k, p = np.array(list(pmf)), np.array(list(pmf.values()))
    out = {w: np.zeros((len(seeds), len(CSL), 3, S)) for w in WINDOWS}
    base = {"static": "static_lt", "fc_normal": "fc_normal_lt", "fc_emp": "fc_emp_lt"}
    for ci, c in enumerate(CSL):
        if aware:
            s = reorder_levels_lt(policy, c, k, p, HIST, F, A)
        else:
            s = reorder_levels_lt(base[policy], c, [float((k * p).sum())], [1.0], HIST, F, A)
        for si, sd in enumerate(seeds):
            r = simulate(D, s, Q, SimConfig(lead_time_pmf=pmf, warmup_days=63, seed=sd, **COST))
            for w, sl in WINDOWS.items():
                out[w][si, ci] = np.stack([r.sales[:, sl].sum(1), r.demand[:, sl].sum(1), r.on_hand[:, sl].sum(1)])
    return out


def iso_reduction(pol, ref, sku_idx, seed_i, target):
    """Relative avg-inventory reduction of pol vs ref at equal aggregate fill rate (NaN if out of range)."""
    vals = []
    for arr in (pol, ref):
        a = arr[seed_i][:, :, sku_idx].sum(axis=2)  # [n_csl, 3]
        fr, inv = a[:, 0] / a[:, 1], a[:, 2]
        o = np.argsort(fr)
        if target < fr.min() or target > fr.max():
            return np.nan
        vals.append(np.interp(target, fr[o], inv[o]))
    return 1 - vals[0] / vals[1]


rows_b, rows_t = [], []
for scen, (pmf, seeds, pairs) in SCEN.items():
    cache = {}
    for pol, ref, aware in pairs:
        for name in (pol, ref):
            if name not in cache:
                cache[name] = per_sku_sums(pmf, name.replace("_lt", "") if not aware else name, aware, seeds)
        print(scen, pol, round(time.time() - t0), "s", flush=True)
        for tgt in TARGETS:
            point = np.nanmean([iso_reduction(cache[pol]["full"], cache[ref]["full"], np.arange(S), i, tgt)
                                for i in range(len(seeds))])
            bs = np.array([iso_reduction(cache[pol]["full"], cache[ref]["full"], rng.integers(0, S, S),
                                         rng.integers(0, len(seeds)), tgt) for _ in range(B)])
            ok = bs[~np.isnan(bs)]
            rows_b.append({"scenario": scen, "policy": pol, "vs": ref, "fill_target": tgt, "point": point,
                           "boot_lo": np.quantile(ok, 0.025) if len(ok) else np.nan,
                           "boot_hi": np.quantile(ok, 0.975) if len(ok) else np.nan,
                           "boot_share_positive": float((ok > 0).mean()) if len(ok) else np.nan,
                           "n_boot_defined": int(len(ok)), "n_seeds": len(seeds)})
            for w in ("first_half", "second_half"):
                v = [iso_reduction(cache[pol][w], cache[ref][w], np.arange(S), i, tgt) for i in range(len(seeds))]
                rows_t.append({"scenario": scen, "policy": pol, "vs": ref, "fill_target": tgt, "window": w,
                               "reduction_mean_over_seeds": float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan,
                               "n_seeds_defined": int(np.sum(~np.isnan(v)))})
out = ROOT / "reports"
pd.DataFrame(rows_b).assign(data_origin="real demand; simulated inventory").to_csv(out / "v04_bootstrap_iso_fill.csv", index=False)
pd.DataFrame(rows_t).assign(data_origin="real demand; simulated inventory").to_csv(out / "v04_time_split_iso_fill.csv", index=False)
(out / "runs/v04_bootstrap.json").write_text(json.dumps({"B": B, "rng_seed": 2026, "windows": {k: [v.start, v.stop] for k, v in WINDOWS.items()},
                                                        "csl_grid": CSL, "runtime_s": round(time.time() - t0)}, indent=2))
print(pd.DataFrame(rows_b).round(4).to_string())
print(pd.DataFrame(rows_t).round(4).to_string())
