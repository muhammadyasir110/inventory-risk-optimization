"""Author-side reproduction check (NOT independent validation) for the inventory study.

1. Re-simulates selected grid points from scratch and compares with reports/v03_policy_runs.csv
   (determinism with common random numbers).
2. Recomputes the iso-fill-rate reductions from the stored runs with its own interpolation and
   compares with reports/v03_iso_fill_comparison.csv and the v0.4 bootstrap point estimates.
3. Checks that every results table carries a data-origin label and that no simulated table claims
   observed data.
4. Writes validation/VALIDATION_REPORT.md and validation/MANIFEST_reports.json. Exit code 1 on failure.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iro.experiment import order_quantity, reorder_levels_lt  # noqa: E402
from iro.simulator import SimConfig, kpis, simulate  # noqa: E402

R = ROOT / "reports"
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


runs = pd.read_csv(R / "v03_policy_runs.csv")
FC = ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz"
if FC.exists():
    z = np.load(FC, allow_pickle=False)
    idx = np.load(ROOT / "data/active_sku_index.npy")
    A, H, F = z["actual"][idx].astype(float), z["hist_actual"][idx].astype(float), z["F_xgb"][idx].astype(float)
    T = F.shape[1]
    Q = order_quantity(H.mean(1), 20.0, 0.01)
    for scen, pmf, pol, csl, seed, k, p in (
        ("det3", {3: 1.0}, "fc_normal", 0.95, 0, [3.0], [1.0]),
        ("det3", {3: 1.0}, "static", 0.99, 0, [3.0], [1.0]),
        ("unif1", {2: 1 / 3, 3: 1 / 3, 4: 1 / 3}, "fc_emp_lt", 0.95, 7, [2, 3, 4], [1 / 3] * 3),
        ("skew", {3: 0.7, 5: 0.2, 7: 0.1}, "static_lt", 0.9, 3, [3, 5, 7], [0.7, 0.2, 0.1]),
    ):
        fn = {"fc_normal": "fc_normal_lt", "static": "static_lt"}.get(pol, pol)
        s = reorder_levels_lt(fn, csl, k, p, H, F, A)
        cfg = SimConfig(lead_time_pmf=pmf, warmup_days=63, seed=seed, holding_cost=0.01, order_cost=20.0, shortage_cost=1.0)
        kk = kpis(simulate(A[:, :T], s, Q, cfg), cfg)
        row = runs[(runs.exp == "grid") & (runs.source == "xgboost") & (runs.scenario == scen) & (runs.policy == pol)
                   & (runs.csl == csl) & (runs.seed == seed)].iloc[0]
        for m in ("fill_rate", "avg_inventory", "total_cost", "cycle_service_level"):
            check(f"re-simulated {scen}/{pol}/CSL {csl}/seed {seed}: {m}", np.isclose(float(kk[m]), row[m], rtol=1e-9),
                  f"{float(kk[m]):.6f} vs {row[m]:.6f}")
else:
    check("forecast input present for re-simulation", False, "run the forecasting pipeline first")

iso = pd.read_csv(R / "v03_iso_fill_comparison.csv")
g = runs[(runs.exp == "grid") & (runs.source == "xgboost")]


def at_fill(sub, tgt, col):
    s = sub.sort_values("fill_rate")
    if not (s.fill_rate.min() <= tgt <= s.fill_rate.max()):
        return np.nan
    return float(np.interp(tgt, s.fill_rate, s[col]))


for _, r in iso.dropna(subset=["inventory_reduction"]).iterrows():
    vals = []
    for sd in sorted(g[g.scenario == r.scenario].seed.unique()):
        a = at_fill(g[(g.scenario == r.scenario) & (g.policy == r.policy) & (g.seed == sd)], r.fill_target, "avg_inventory")
        b = at_fill(g[(g.scenario == r.scenario) & (g.policy == r.vs) & (g.seed == sd)], r.fill_target, "avg_inventory")
        vals.append(1 - a / b)
    v = np.nanmean(vals)
    check(f"iso-fill {r.scenario} {r.policy} vs {r.vs} @ {r.fill_target}", abs(v - r.inventory_reduction) < 1e-4,
          f"{v:.4f} vs {r.inventory_reduction:.4f}")

bs = pd.read_csv(R / "v04_bootstrap_iso_fill.csv")
for _, r in bs.iterrows():
    m = iso[(iso.scenario == r.scenario) & (iso.policy == r.policy) & (iso.fill_target == r.fill_target)]
    if len(m) and not np.isnan(m.inventory_reduction.iloc[0]):
        check(f"bootstrap point = v0.3 iso-fill ({r.scenario} {r.policy} @ {r.fill_target})",
              abs(r.point - m.inventory_reduction.iloc[0]) < 2e-3, f"{r.point:.4f} vs {m.inventory_reduction.iloc[0]:.4f}")
    check(f"bootstrap interval contains point ({r.scenario} {r.policy} @ {r.fill_target})", r.boot_lo <= r.point <= r.boot_hi)

dp = pd.read_csv(R / "v05_dependence_bootstrap.csv")
check("v05 bootstrap has 12 comparisons x 6 schemes", len(dp) == 72 and dp.groupby(["scenario", "policy", "fill_target"]).ngroups == 12)
for _, r in dp[dp.scheme == "sf_week"].iterrows():
    m = iso[(iso.scenario == r.scenario) & (iso.policy == r.policy) & (iso.fill_target == r.fill_target)]
    if len(m) and not np.isnan(m.inventory_reduction.iloc[0]):
        check(f"v05 point = v0.3 iso-fill ({r.scenario} {r.policy} @ {r.fill_target})",
              abs(r.point - m.inventory_reduction.iloc[0]) < 2e-3, f"{r.point:.4f} vs {m.inventory_reduction.iloc[0]:.4f}")
check("v05 intervals contain point (all schemes)", ((dp.lo <= dp.point) & (dp.point <= dp.hi)).all())
check("v05 undefined replicates <= 5% in every cell", (dp.n_defined >= 950).all(), f"min {dp.n_defined.min()}")
check("v05 iid scheme reproduces v0.4 within MC error (|diff| < 0.01 on limits)",
      (dp[dp.scheme == "iid"].reset_index(drop=True)[["lo", "hi"]].values
       - bs.sort_values(["scenario", "policy", "fill_target"]).set_index(["scenario", "policy", "fill_target"])
       .loc[list(map(tuple, dp[dp.scheme == "iid"][["scenario", "policy", "fill_target"]].values))][["boot_lo", "boot_hi"]].values).__abs__().max() < 0.01)

d6 = pd.read_csv(R / "v06_cost_and_source_bootstrap.csv")
check("v06 bootstrap has 10 contrasts x 2 targets x 2 metrics x 2 schemes", len(d6) == 80, f"{len(d6)} rows")
for _, r in d6[(d6.scheme == "sf_week") & (d6.contrast == "policy_vs_static")].iterrows():
    m = iso[(iso.scenario == r.scenario) & (iso.policy == r.policy) & (iso.fill_target == r.fill_target)]
    col = "inventory_reduction" if r.metric == "inventory_reduction" else "cost_reduction"
    check(f"v06 {r.metric} point = v0.3 iso-fill ({r.scenario} {r.policy} @ {r.fill_target})",
          abs(r.point - m[col].iloc[0]) < 2e-3, f"{r.point:.4f} vs {m[col].iloc[0]:.4f}")
fs = pd.read_csv(R / "v03_forecast_source_iso_fill.csv", header=[0, 1], index_col=[0, 1, 2])
for _, r in d6[(d6.scheme == "sf_week") & (d6.contrast == "xgboost_vs_seasonal_ma_forecasts")].iterrows():
    row = fs.loc[(r.scenario, r.policy, r.fill_target)]
    k = "avg_inventory" if r.metric == "inventory_reduction" else "total_cost"
    ref = 1 - row[(k, "xgboost")] / row[(k, "seasonal_ma")]
    check(f"v06 forecast-source {r.metric} point = v0.3 ({r.scenario} {r.policy} @ {r.fill_target})",
          abs(r.point - ref) < 2e-3, f"{r.point:.4f} vs {ref:.4f}")
check("v06 intervals contain points", ((d6.lo <= d6.point) & (d6.point <= d6.hi)).all())
check("v06 undefined replicates <= 6% in every cell", (d6.n_defined >= 940).all(), f"min {d6.n_defined.min()}")
check("v06 headline cost interval (det3 fc_normal @0.99) excludes zero",
      bool((d6.query("scheme=='sf_week' and scenario=='det3' and policy=='fc_normal' and fill_target==0.99 and metric=='cost_reduction' and contrast=='policy_vs_static'").lo > 0).all()))

rc = pd.read_csv(R / "v05_risk_pr_auc_ci.csv")
rm_ = pd.read_csv(R / "v03_risk_models.csv")
for _, r in rc[rc.contrast == "PR-AUC"].iterrows():
    m = rm_[(rm_.scenario == r.scenario) & (rm_.trajectory == r.trajectory) & (rm_.model == r.model)]
    check(f"v05 PR-AUC point = v0.3 table ({r.scenario} {r.trajectory} {r.model})", abs(m.PR_AUC.iloc[0] - r.point) < 1e-9,
          f"{r.point:.4f} vs {m.PR_AUC.iloc[0]:.4f}")
check("v05 PR-AUC intervals contain points", ((rc.lo <= rc.point) & (rc.point <= rc.hi)).all())

for f in ("v06_cost_and_source_bootstrap.csv", "v05_risk_pr_auc_ci.csv", "v05_dependence_bootstrap.csv", "v03_policy_runs.csv", "v03_risk_models.csv", "v03_risk_decision_value.csv", "v04_bootstrap_iso_fill.csv",
          "v04_time_split_iso_fill.csv", "policies_all.csv", "s6_risk_models.csv"):
    d = pd.read_csv(R / f)
    lab = d["data_origin"].astype(str).str.lower() if "data_origin" in d else pd.Series(["<missing>"])
    check(f"{f} labelled simulated", lab.str.contains("simulated").all(), lab.iloc[0])

man = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(R.rglob("*")) if p.is_file() and "archive" not in p.parts}
(ROOT / "validation/MANIFEST_reports.json").write_text(json.dumps(man, indent=1))
n_fail = sum(not ok for _, ok, _ in checks)
lines = ["# Validation report (author-side reproduction, not independent validation)", "",
         f"Checks: {len(checks)}; passed: {len(checks) - n_fail}; failed: {n_fail}.", "", "| Check | Result | Detail |", "|---|---|---|"]
lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in checks]
lines += ["", f"Report-artifact manifest: `validation/MANIFEST_reports.json` ({len(man)} files, SHA-256)."]
(ROOT / "validation/VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[:3]))
for n, ok, d in checks:
    if not ok:
        print("FAIL:", n, d)
sys.exit(1 if n_fail else 0)
