"""Stockout-risk dataset construction from SIMULATED trajectories.

Label (simulated): y[i, t] = 1 if the simulator records any lost sale for SKU i
on days t+1 .. t+k (k = label horizon). Features use only what a planner would
see at the END of day t: on-hand, inventory position, open pipeline, recent
demand statistics, the forecast for t+1..t+k and its uncertainty, the policy's
reorder level and the lead time. The test `test_risk_features_past_only`
checks that features at t do not move when the future is altered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulator import SimResult


def _roll(M, t, w, fn):
    return fn(M[:, max(0, t - w + 1) : t + 1], axis=1)


def build_risk_dataset(
    res: SimResult,
    k: int = 7,
    start: int = 28,
    stride: int = 1,
    fc_mean: np.ndarray | None = None,  # [S, T] forecast of demand over t+1..t+k made at t
    fc_sigma: np.ndarray | None = None,  # [S, T] its uncertainty (past-only estimate)
    lead_time: float | None = None,
    sku_meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    S, T = res.demand.shape
    if start >= T - k:
        raise ValueError(f"start={start} leaves no day with a full {k}-day label window (T={T})")
    blocks = []
    for t in range(start, T - k, stride):
        oh = res.on_hand[:, t]
        ip = res.position[:, t]
        d7 = _roll(res.demand, t, 7, np.mean)
        d28 = _roll(res.demand, t, 28, np.mean)
        sd28 = _roll(res.demand, t, 28, np.std)
        f = {
            "sku": np.arange(S),
            "t": t,
            "on_hand": oh,
            "inv_position": ip,
            "pipeline": ip - oh,
            "reorder_level": res.reorder_level[:, t],
            "gap_to_reorder": ip - res.reorder_level[:, t],
            "dmean_7": d7,
            "dmean_28": d28,
            "dstd_28": sd28,
            "days_of_cover": np.where(d28 > 0, oh / np.maximum(d28, 1e-9), 999.0),
            "recent_stockout_28": _roll(res.lost > 0, t, 28, np.mean),
            "dow": t % 7,
        }
        if fc_mean is not None:
            f["fc_demand_k"] = fc_mean[:, t]
            f["cover_vs_fc"] = oh - fc_mean[:, t]
        if fc_sigma is not None:
            f["fc_sigma_k"] = fc_sigma[:, t]
        if lead_time is not None:
            f["lead_time"] = np.full(S, lead_time)
        df = pd.DataFrame(f)
        df["y"] = (res.lost[:, t + 1 : t + 1 + k].sum(axis=1) > 1e-9).astype(np.int8)
        blocks.append(df)
    out = pd.concat(blocks, ignore_index=True)
    if sku_meta is not None:
        out = out.merge(sku_meta, left_on="sku", right_index=True, how="left")
    out["data_origin"] = "simulated"
    return out
