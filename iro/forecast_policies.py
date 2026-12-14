r"""Reorder-level rules that consume Project 1 forecasts.

Forecast interface (produced by retail-demand-forecasting-xai, see
docs/FORECAST_INTERFACE.md): for every SKU i and origin day t, a lead-time
demand summary over days t+1..t+L:
    mu[i, t]     point forecast of lead-time demand (sum of daily point forecasts)
    q[i, t]      forecast tau-quantile of lead-time demand (if available)
    sigma[i, t]  std of lead-time forecast error, estimated on PAST backtest
                 residuals only (rolling, never using errors after t)

Policies
    static          s = d_hist L + z sigma_hist sqrt(L)            (classical ROP)
    forecast_aware  s_t = mu[i,t] + z * sigma[i,t]                  (point forecast + SS)
    quantile_aware  s_t = q_tau[i,t], tau = target CSL              (direct quantile)
"""
from __future__ import annotations

import numpy as np

from .policies import z_for_csl


def static_level(hist_mean, hist_std, L, csl, T):
    s = np.asarray(hist_mean) * L + z_for_csl(csl) * np.asarray(hist_std) * np.sqrt(L)
    return np.repeat(s[:, None], T, axis=1)


def forecast_aware_level(mu, sigma, csl):
    return np.asarray(mu) + z_for_csl(csl) * np.asarray(sigma)


def quantile_level(q):
    return np.asarray(q, dtype=float)


def rolling_error_sigma(errors: np.ndarray, window: int = 56, min_periods: int = 14, fallback=None):
    """sigma[i, t] = std of errors[i, t-window .. t-1]; strictly past-only.
    errors[i, t] must be the lead-time forecast error that is fully REALISED by
    day t (caller's responsibility, see docs)."""
    S, T = errors.shape
    out = np.full((S, T), np.nan)
    for t in range(T):
        lo = max(0, t - window)
        blk = errors[:, lo:t]
        if blk.shape[1] >= min_periods:
            out[:, t] = np.nanstd(blk, axis=1)
    if fallback is not None:
        fb = np.broadcast_to(np.asarray(fallback, dtype=float).reshape(-1, 1), (S, T))
        out = np.where(np.isnan(out), fb, out)
    return out
