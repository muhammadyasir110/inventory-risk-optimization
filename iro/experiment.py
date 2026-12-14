"""Glue between the forecast interface (v1) and the simulator.

Interface v1 (produced by retail-demand-forecasting-xai/scripts/export_forecasts_for_inventory.py):
    actual [S, T+7]  real daily sales; day d of the simulation = actual[:, d]
    F      [S, T, 7] forecast issued at the END of day d for days d+1..d+7
    hist_actual [S, n] real daily sales before the simulation (static policies)

Lead-time quantities for decision day d and lead time L:
    mu[:, d]      = sum_{h=1..L} F[:, d, h-1]
    LTD[:, d]     = sum_{u=d+1..d+L} actual[:, u]       (realised at end of day d+L)
    E_real[:, t]  = LTD[:, t-L] - mu[:, t-L]            (the newest error KNOWN at day t)
"""
from __future__ import annotations

import numpy as np

from .forecast_policies import forecast_aware_level, rolling_error_sigma, static_level
from .policies import eoq, z_for_csl


def lead_time_sums(F, actual, L):
    S, T, _ = F.shape
    mu = F[:, :, :L].sum(axis=2)
    ltd = np.stack([actual[:, d + 1 : d + L + 1].sum(axis=1) for d in range(T)], axis=1)
    return mu, ltd


def realised_errors(mu, ltd, L):
    S, T = mu.shape
    E = np.full((S, T), np.nan)
    E[:, L:] = (ltd - mu)[:, : T - L]
    return E


def rolling_error_quantile(E, tau, window=56, min_periods=28, fallback=None):
    S, T = E.shape
    out = np.full((S, T), np.nan)
    for t in range(T):
        blk = E[:, max(0, t - window) : t]
        if np.sum(~np.isnan(blk[0])) >= min_periods:
            out[:, t] = np.nanquantile(blk, tau, axis=1)
    if fallback is not None:
        fb = np.broadcast_to(np.asarray(fallback, float).reshape(-1, 1), (S, T))
        out = np.where(np.isnan(out), fb, out)
    return out


def order_quantity(hist_mean, order_cost, holding_cost_day, min_q=1.0):
    Q = eoq(hist_mean * 365.0, order_cost, holding_cost_day * 365.0)
    return np.maximum(np.round(Q), min_q)


def reorder_levels(policy, csl, L, hist, F=None, actual=None, window=56):
    """Return s [S, T] for a policy name in {static, fc_normal, fc_empirical}."""
    hmean, hstd = hist.mean(axis=1), hist.std(axis=1)
    static_s = static_level(hmean, hstd, L, csl, 1)[:, 0]
    if policy == "static":
        T = F.shape[1]
        return np.repeat(static_s[:, None], T, axis=1)
    mu, ltd = lead_time_sums(F, actual, L)
    E = realised_errors(mu, ltd, L)
    if policy == "fc_normal":
        sig = rolling_error_sigma(np.nan_to_num(E, nan=np.nan), window, 28, fallback=hstd * np.sqrt(L))
        sig = np.where(np.isnan(sig), (hstd * np.sqrt(L))[:, None], sig)
        return forecast_aware_level(mu, sig, csl)
    if policy == "fc_empirical":
        fb = z_for_csl(csl) * hstd * np.sqrt(L)
        q = rolling_error_quantile(E, csl, window, 28, fallback=fb)
        return mu + q
    raise ValueError(policy)
