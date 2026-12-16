"""v0.3 stockout-risk study (SIMULATED labels on real demand).

1. Risk models on four trajectories: {static, fc_emp} under deterministic L=3 and their
   lead-time-aware versions {static_lt, fc_emp_lt} under L ~ U{2,3,4} (seed 0), all at CSL 0.90.
2. Compare ML models with a transparent heuristic score (negative days of cover), which needs no training.
3. Spike analysis: share of test positives whose 7-day realised demand exceeded the forecast by more
   than 2 past-only error SDs ("demand spike"), and model recall on spike vs non-spike positives.
4. Decision value: on test days only, an alert triggers an expedited order of Q units (1-day lead time,
   fee 40 = 2K per expedite). Alert rules: none, XGBoost risk > threshold (chosen on validation days to
   maximise F1, then fixed), heuristic days-of-cover < 2, and a label oracle (upper bound).
   Costs and lost units are measured on test days. The risk model was trained on the no-intervention
   trajectory, so deployment changes the state distribution it sees (feedback); this is reported, not hidden.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score,  # noqa: E402
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from iro.experiment import order_quantity, reorder_levels_lt  # noqa: E402
from iro.forecast_policies import rolling_error_sigma  # noqa: E402
from iro.risk import build_risk_dataset  # noqa: E402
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
K_LAB, TR_END, VA_END, TEST0 = 7, 140, 170, 171
fc7 = F.sum(axis=2)
ltd7 = np.stack([A[:, d + 1 : d + 8].sum(1) for d in range(T)], axis=1)
E7 = np.full((S, T), np.nan)
E7[:, 7:] = (ltd7 - fc7)[:, : T - 7]
sig7 = rolling_error_sigma(E7, 56, 28, fallback=HIST.std(1) * np.sqrt(7))
fam = pd.Series(z["series_ids"][idx]).str.split("|", n=1).str[1].astype("category").cat.codes.to_numpy()
meta = pd.DataFrame({"family_code": fam})
TRAJ = {"det3": ({3: 1.0}, {"static": ("static_lt", [3.0], [1.0]), "fc_emp": ("fc_emp_lt", [3.0], [1.0])}),
        "unif1": ({2: 1 / 3, 3: 1 / 3, 4: 1 / 3}, {"static_lt": ("static_lt", [2, 3, 4], [1 / 3] * 3),
                                                   "fc_emp_lt": ("fc_emp_lt", [2, 3, 4], [1 / 3] * 3)})}


def ece(y, p, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def models():
    return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=2, random_state=0),
            "xgboost": xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.8, nthread=2, random_state=0)}


def metrics(y, score, th):
    yhat = score >= th
    out = {"PR_AUC": average_precision_score(y, score), "ROC_AUC": roc_auc_score(y, score),
           "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
           "F1": f1_score(y, yhat), "threshold": float(th), "alert_rate": float(yhat.mean())}
    if 0 <= score.min() and score.max() <= 1:
        out.update({"Brier": brier_score_loss(y, score), "ECE": ece(y, score)})
    return out


def best_threshold(y, s):
    cand = np.unique(np.quantile(s, np.linspace(0.5, 0.995, 120)))
    return cand[np.argmax([f1_score(y, s >= c) for c in cand])]


rows, spike_rows, dv_rows = [], [], []
score_rows = []  # v0.5: test-set scores kept for dependence-aware PR-AUC intervals (data/derived/, not published)
for scen, (pmf, pols) in TRAJ.items():
    k = np.array(list(pmf))
    p = np.array(list(pmf.values()))
    Lm = float((k * p).sum())
    for pol, (fn, ks, ps) in pols.items():
        s = reorder_levels_lt(fn, 0.90, ks, ps, HIST, F, A)
        cfg = SimConfig(lead_time_pmf=pmf, warmup_days=63, seed=0, **COST)
        res = simulate(D, s, Q, cfg)
        ds = build_risk_dataset(res, k=K_LAB, start=63, fc_mean=fc7, fc_sigma=sig7, lead_time=Lm, sku_meta=meta)
        feats = [c for c in ds.columns if c not in ("sku", "t", "y", "data_origin")]
        tr, va, te = ds[ds.t <= TR_END], ds[(ds.t > TR_END) & (ds.t <= VA_END)], ds[ds.t >= TEST0]
        fitted = {}
        for name, mdl in models().items():
            mdl.fit(tr[feats], tr.y)
            pv, pt = mdl.predict_proba(va[feats])[:, 1], mdl.predict_proba(te[feats])[:, 1]
            th = best_threshold(va.y.to_numpy(), pv)
            rows.append({"scenario": scen, "trajectory": pol, "model": name, "prevalence_test": float(te.y.mean()),
                         **metrics(te.y.to_numpy(), pt, th)})
            fitted[name] = mdl
            score_rows.append(pd.DataFrame({"scenario": scen, "trajectory": pol, "model": name, "sku": te.sku.to_numpy(),
                                            "t": te.t.to_numpy(), "y": te.y.to_numpy(), "score": pt}))
        hv, ht = -va.days_of_cover.to_numpy(), -te.days_of_cover.to_numpy()
        score_rows.append(pd.DataFrame({"scenario": scen, "trajectory": pol, "model": "heuristic_neg_days_of_cover",
                                        "sku": te.sku.to_numpy(), "t": te.t.to_numpy(), "y": te.y.to_numpy(), "score": ht}))
        rows.append({"scenario": scen, "trajectory": pol, "model": "heuristic_neg_days_of_cover",
                     "prevalence_test": float(te.y.mean()), **metrics(te.y.to_numpy(), ht, best_threshold(va.y.to_numpy(), hv))})
        print(scen, pol, "models done", round(time.time() - t0), flush=True)

        # spike analysis on test positives
        xg = fitted["xgboost"]
        pt = xg.predict_proba(te[feats])[:, 1]
        th = rows[-2]["threshold"]
        tt, ss = te.t.to_numpy(), te.sku.to_numpy()
        zscore = (ltd7[ss, tt] - fc7[ss, tt]) / np.maximum(sig7[ss, tt], 1e-9)
        spike = zscore > 2
        pos = te.y.to_numpy() == 1
        alert = pt >= th
        spike_rows.append({"scenario": scen, "trajectory": pol, "n_test_pos": int(pos.sum()),
                           "share_pos_with_spike": float(spike[pos].mean()),
                           "share_neg_with_spike": float(spike[~pos].mean()),
                           "recall_on_spike_pos": float(alert[pos & spike].mean()) if (pos & spike).any() else np.nan,
                           "recall_on_nonspike_pos": float(alert[pos & ~spike].mean()) if (pos & ~spike).any() else np.nan,
                           "fp_share_low_cover": float((te.days_of_cover.to_numpy()[alert & ~pos] < 3).mean()) if (alert & ~pos).any() else np.nan})

        # decision value: alert-triggered expedite on test days
        def make_fn(rule):
            last = np.full(S, -99)

            def fn(t, st):
                if t < TEST0 or t >= T - K_LAB:
                    return np.zeros(S)
                oh, pipe = st["on_hand"], st["pipeline"]
                lo = max(0, t - 27)
                d28 = D[:, lo:t + 1].mean(1)
                if rule == "heuristic":
                    trig = np.where(d28 > 0, oh / np.maximum(d28, 1e-9), 999) < 2
                elif rule == "oracle":
                    trig = res.lost[:, t + 1:t + 1 + K_LAB].sum(1) > 0
                else:
                    X = pd.DataFrame({
                        "on_hand": oh, "inv_position": oh + pipe, "pipeline": pipe, "reorder_level": s[:, t],
                        "gap_to_reorder": oh + pipe - s[:, t], "dmean_7": D[:, max(0, t - 6):t + 1].mean(1),
                        "dmean_28": d28, "dstd_28": D[:, lo:t + 1].std(1),
                        "days_of_cover": np.where(d28 > 0, oh / np.maximum(d28, 1e-9), 999.0),
                        "recent_stockout_28": (st["hist"]["lost"][:, lo:t + 1] > 0).mean(1), "dow": np.full(S, t % 7),
                        "fc_demand_k": fc7[:, t], "cover_vs_fc": oh - fc7[:, t], "fc_sigma_k": sig7[:, t],
                        "lead_time": np.full(S, Lm), "family_code": fam})[feats]
                    trig = xg.predict_proba(X)[:, 1] >= th
                trig &= (t - last) >= K_LAB  # at most one expedite per SKU per week
                last[trig] = t
                return np.where(trig, Q, 0.0)
            return fn

        for rule in ("none", "xgboost_alert", "heuristic", "oracle"):
            cfg_e = SimConfig(lead_time_pmf=pmf, warmup_days=63, seed=0, expedite_cost=40.0, **COST)
            r = simulate(D, s, Q, cfg_e, expedite_fn=None if rule == "none" else make_fn(rule))
            w = slice(TEST0, T)
            hold = 0.01 * r.on_hand[:, w].sum()
            ordc = 20.0 * (r.orders[:, w] > 0).sum()
            lost = r.lost[:, w].sum()
            n_exp = int((r.expedited[:, w] > 0).sum())
            dv_rows.append({"scenario": scen, "trajectory": pol, "rule": rule, "lost_units": float(lost),
                            "fill_rate": float(1 - lost / r.demand[:, w].sum()), "n_expedites": n_exp,
                            "holding": float(hold), "ordering": float(ordc), "shortage": float(lost),
                            "expedite_fees": 40.0 * n_exp, "total_cost": float(hold + ordc + lost + 40.0 * n_exp)})
        print(scen, pol, "decision value done", round(time.time() - t0), flush=True)

out = ROOT / "reports"
rm = pd.DataFrame(rows)
rm["data_origin"] = "simulated labels"
rm.to_csv(out / "v03_risk_models.csv", index=False)
(ROOT / "data/derived").mkdir(parents=True, exist_ok=True)
pd.concat(score_rows, ignore_index=True).to_parquet(ROOT / "data/derived/v05_risk_test_scores.parquet")
pd.DataFrame(spike_rows).to_csv(out / "v03_risk_spike_analysis.csv", index=False)
dv = pd.DataFrame(dv_rows)
dv["data_origin"] = "simulated"
dv.to_csv(out / "v03_risk_decision_value.csv", index=False)
(out / "runs/v03_risk.json").write_text(json.dumps({"label_days": K_LAB, "splits": {"train": "63-140", "val": "141-170", "test": "171-end"},
                                                   "csl": 0.90, "expedite_fee": 40.0, "expedite_lead_time": 1,
                                                   "runtime_s": round(time.time() - t0)}, indent=2))
print(rm.round(3).to_string())
print(pd.DataFrame(spike_rows).round(3).to_string())
print(dv.round(1).to_string())
