"""v0.5: dependence-aware intervals for the stockout-risk PR-AUC results (SIMULATED labels).

v0.3 reported PR-AUC from one test period without uncertainty. Here the saved test-set scores
(data/derived/v05_risk_test_scores.parquet, written by run_risk_v03.py; not published) are re-scored with
crossed store / family clusters and weekly blocks of the test days resampled independently (product
weights, as in bootstrap_v05.py). PR-AUC = weighted average precision (sklearn). Models are not refitted;
the train/validation/test split is unchanged. Output: reports/v05_risk_pr_auc_ci.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

B = 1000
sc = pd.read_parquet(ROOT / "data/derived/v05_risk_test_scores.parquet")
z = np.load(ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz", allow_pickle=False)
ids = z["series_ids"][np.load(ROOT / "data/active_sku_index.npy")]
st_u, st_i = np.unique([s.split("|", 1)[0] for s in ids], return_inverse=True)
fa_u, fa_i = np.unique([s.split("|", 1)[1] for s in ids], return_inverse=True)
HEUR = "heuristic_neg_days_of_cover"
rows = []
for gi, ((scen, traj), g) in enumerate(sc.groupby(["scenario", "trajectory"], sort=False)):
    piv = g.pivot_table(index=["sku", "t"], columns="model", values="score")
    y = g[g.model == HEUR].set_index(["sku", "t"]).y.reindex(piv.index).to_numpy()
    sku = piv.index.get_level_values(0).to_numpy()
    t = piv.index.get_level_values(1).to_numpy()
    wk = (t - t.min()) // 7
    nw = int(wk.max()) + 1
    models = list(piv.columns)
    point = {m: average_precision_score(y, piv[m].to_numpy()) for m in models}
    rng = np.random.default_rng([2028, gi])
    bs = {m: np.empty(B) for m in models}
    for b in range(B):
        ws = np.bincount(rng.integers(0, len(st_u), len(st_u)), minlength=len(st_u))[st_i[sku]]
        wf = np.bincount(rng.integers(0, len(fa_u), len(fa_u)), minlength=len(fa_u))[fa_i[sku]]
        ww = np.bincount(rng.integers(0, nw, nw), minlength=nw)[wk]
        w = (ws * wf * ww).astype(float)
        keep = w > 0
        for m in models:
            bs[m][b] = average_precision_score(y[keep], piv[m].to_numpy()[keep], sample_weight=w[keep])
    for m in models:
        rows.append({"scenario": scen, "trajectory": traj, "model": m, "contrast": "PR-AUC", "point": point[m],
                     "lo": np.quantile(bs[m], 0.025), "hi": np.quantile(bs[m], 0.975)})
        if m != HEUR:
            d = bs[m] - bs[HEUR]
            rows.append({"scenario": scen, "trajectory": traj, "model": m, "contrast": "PR-AUC minus heuristic",
                         "point": point[m] - point[HEUR], "lo": np.quantile(d, 0.025), "hi": np.quantile(d, 0.975),
                         "share_positive": float((d > 0).mean())})
    print(scen, traj, "done", flush=True)
out = pd.DataFrame(rows).assign(prevalence_test=np.nan, data_origin="simulated labels", B=B)
for (scen, traj), g in sc[sc.model == HEUR].groupby(["scenario", "trajectory"]):
    out.loc[(out.scenario == scen) & (out.trajectory == traj), "prevalence_test"] = g.y.mean()
out.to_csv(ROOT / "reports/v05_risk_pr_auc_ci.csv", index=False)
print(out.round(3).to_string())
