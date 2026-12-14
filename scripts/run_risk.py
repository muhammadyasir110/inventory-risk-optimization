"""S6: stockout-risk prediction on SIMULATED trajectories (real demand, simulated inventory).

Trajectory: fc_empirical policy, CSL 0.90, L = 3, XGBoost forecasts (from run_policies setup).
Label: any simulated lost sale in days t+1..t+7.
Splits: chronological (train days 63-140, validation 141-170, test 171-T-8);
second protocol: 20% of SKUs never seen in training (tested on the test days).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from iro.experiment import order_quantity, reorder_levels  # noqa: E402
from iro.forecast_policies import rolling_error_sigma  # noqa: E402
from iro.risk import build_risk_dataset  # noqa: E402
from iro.simulator import SimConfig, simulate  # noqa: E402

FC = ROOT.parent / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz"
z = np.load(FC, allow_pickle=False)
idx = np.load(ROOT / "data/active_sku_index.npy")
actual, hist, F = z["actual"][idx].astype(float), z["hist_actual"][idx].astype(float), z["F_xgb"][idx].astype(float)
S, T, _ = F.shape
L, K = 3, 7
s = reorder_levels("fc_empirical", 0.90, L, hist, F, actual)
Q = order_quantity(hist.mean(1), 20.0, 0.01)
cfg = SimConfig(lead_time_mean=L, warmup_days=63, holding_cost=0.01, order_cost=20.0, shortage_cost=1.0)
res = simulate(actual[:, :T], s, Q, cfg)

fc7 = F.sum(axis=2)  # forecast of demand over t+1..t+7, issued at end of day t
ltd7 = np.stack([actual[:, d + 1 : d + 8].sum(1) for d in range(T)], axis=1)
E7 = np.full((S, T), np.nan)
E7[:, 7:] = (ltd7 - fc7)[:, : T - 7]  # realised by day t
sig7 = rolling_error_sigma(E7, 56, 28, fallback=hist.std(1) * np.sqrt(7))
fam = pd.Series(z["series_ids"][idx]).str.split("|", n=1).str[1]
meta = pd.DataFrame({"family_code": fam.astype("category").cat.codes.to_numpy()})
ds = build_risk_dataset(res, k=K, start=63, fc_mean=fc7, fc_sigma=sig7, lead_time=L, sku_meta=meta)

FEATS = [c for c in ds.columns if c not in ("sku", "t", "y", "data_origin")]
FC_FEATS = ["fc_demand_k", "cover_vs_fc", "fc_sigma_k"]
tr, va, te = ds[ds.t <= 140], ds[(ds.t > 140) & (ds.t <= 170)], ds[ds.t > 170]
rng = np.random.default_rng(0)
held = set(rng.choice(S, int(0.2 * S), replace=False))


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=2, random_state=0),
        "xgboost": xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, nthread=2, random_state=0),
    }


def evaluate(tag, feats, tr, va, te):
    rows, fitted = [], {}
    for name, m in models().items():
        m.fit(tr[feats], tr.y)
        pv, pt = m.predict_proba(va[feats])[:, 1], m.predict_proba(te[feats])[:, 1]
        ths = np.linspace(0.05, 0.95, 91)
        th = ths[np.argmax([f1_score(va.y, pv >= t_) for t_ in ths])]  # threshold chosen on validation
        rows.append({"protocol": tag, "model": name, "n_features": len(feats), "test_prevalence": float(te.y.mean()),
                     "PR_AUC": average_precision_score(te.y, pt), "ROC_AUC": roc_auc_score(te.y, pt),
                     "F1": f1_score(te.y, pt >= th), "threshold": float(th),
                     "Brier": brier_score_loss(te.y, pt), "ECE": ece(te.y.to_numpy(), pt)})
        fitted[name] = m
        print(rows[-1], flush=True)
    return rows, fitted


rows, fitted = evaluate("chronological", FEATS, tr, va, te)
r2, _ = evaluate("chronological_no_forecast_feats", [f for f in FEATS if f not in FC_FEATS], tr, va, te)
r3, _ = evaluate("unseen_skus", FEATS, tr[~tr.sku.isin(held)], va[~va.sku.isin(held)], te[te.sku.isin(held)])
out = pd.DataFrame(rows + r2 + r3)
out["data_origin"] = "simulated labels"
rep = ROOT / "reports"
out.to_csv(rep / "s6_risk_models.csv", index=False)

xg = fitted["xgboost"]
samp = te.sample(min(10000, len(te)), random_state=0)
contrib = xg.get_booster().predict(xgb.DMatrix(samp[FEATS]), pred_contribs=True)[:, :-1]
shap_imp = pd.Series(np.abs(contrib).mean(0), index=FEATS).sort_values(ascending=False)
shap_imp.to_csv(rep / "s6_shap_importance.csv", header=["mean_abs_shap_logodds"])
pd.DataFrame(contrib, columns=FEATS).assign(sku=samp.sku.to_numpy(), t=samp.t.to_numpy(), y=samp.y.to_numpy()).to_parquet(
    ROOT / "data/s6_shap_test_sample.parquet", index=False)
coef = pd.Series(fitted["logistic"][-1].coef_[0], index=FEATS).sort_values(key=np.abs, ascending=False)
coef.to_csv(rep / "s6_logistic_coefficients.csv", header=["std_coef"])
ds.to_parquet(ROOT / "data/s6_risk_dataset.parquet", index=False)
(rep / "runs/s6.json").write_text(json.dumps({"n_rows": len(ds), "prevalence_all": float(ds.y.mean()),
                                             "features": FEATS, "label_horizon_days": K, "policy": "fc_empirical CSL0.90 L3"}, indent=2))
print(out.round(4).to_string(index=False))
print(shap_imp.head(8).round(4))
