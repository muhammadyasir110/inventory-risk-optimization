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
    S, T, Hmax = F.shape
    if not 1 <= L <= Hmax:
        raise ValueError(f"lead time {L} outside the forecast horizon 1..{Hmax}")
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


# ---------------------------------------------------------------------------
# v0.3: lead-time uncertainty and periodic review
# ---------------------------------------------------------------------------
def lead_time_sums_frac(F, actual, L_mean: float):
    """Lead-time sums for a possibly fractional mean lead time:
    mu = sum_{h<=floor(L)} F_h + frac * F_{floor(L)+1}; same weights for realised demand."""
    S, T, Hmax = F.shape
    Lf = int(np.floor(L_mean))
    frac = L_mean - Lf
    if Lf + (frac > 0) > Hmax:
        raise ValueError(f"mean lead time {L_mean} exceeds forecast horizon {Hmax}")
    w = np.zeros(Hmax)
    w[:Lf] = 1.0
    if frac > 0:
        w[Lf] = frac
    mu = (F * w).sum(axis=2)
    ltd = np.stack([(actual[:, d + 1 : d + 1 + Hmax] * w).sum(axis=1) for d in range(T)], axis=1)
    return mu, ltd


def reorder_levels_lt(policy: str, csl: float, lt_support, lt_probs, hist, F, actual, window: int = 56):
    """Reorder levels that account for lead-time variability (sigma_L), using only information
    available at decision time: the lead-time distribution (assumed known, e.g. estimated from
    supplier history), past realised forecast errors and the current forecast.

    static_lt   : s = d L + z sqrt(L sigma_d^2 + d^2 sigma_L^2)                    (textbook)
    fc_normal_lt: s_t = mu_t + z sqrt(sigma_e,t^2 + dhat_t^2 sigma_L^2), dhat_t = mu_t / L
    fc_emp_lt   : s_t = mu_t + CSL-quantile of {e + dhat_t (l - L)}, e over the last `window`
                  realised errors, l ~ lead-time pmf (exact discrete convolution, weighted quantile)
    with L = E[lead time] (fractional allowed) and z = Phi^{-1}(CSL).
    """
    k = np.asarray(lt_support, float)
    p = np.asarray(lt_probs, float)
    L = float((k * p).sum())
    sL = float(np.sqrt(((k - L) ** 2 * p).sum()))
    z = z_for_csl(csl)
    hmean, hstd = hist.mean(axis=1), hist.std(axis=1)
    if policy == "static_lt":
        s = hmean * L + z * np.sqrt(L * hstd**2 + hmean**2 * sL**2)
        return np.repeat(s[:, None], F.shape[1], axis=1)
    mu, ltd = lead_time_sums_frac(F, actual, L)
    Lr = int(np.ceil(L))
    E = np.full(mu.shape, np.nan)
    E[:, Lr:] = (ltd - mu)[:, : mu.shape[1] - Lr]  # error of origin t-ceil(L): fully realised by day t
    dhat = mu / max(L, 1e-9)
    fb_sd = np.sqrt(L * hstd**2 + hmean**2 * sL**2)
    if policy == "fc_normal_lt":
        sig = rolling_error_sigma(E, window, 28, fallback=hstd * np.sqrt(L))
        return mu + z * np.sqrt(sig**2 + dhat**2 * sL**2)
    if policy == "fc_emp_lt":
        S, T = mu.shape
        out = np.empty((S, T))
        for t in range(T):
            blk = E[:, max(0, t - window) : t]
            ok = ~np.isnan(blk[0]) if blk.shape[1] else np.array([], bool)
            if ok.sum() < 28:
                out[:, t] = z * fb_sd
                continue
            e = blk[:, ok]  # [S, n]
            cand = e[:, :, None] + dhat[:, t][:, None, None] * (k - L)[None, None, :]  # [S, n, K]
            wts = np.broadcast_to(p / e.shape[1], cand.shape).reshape(S, -1)
            c = cand.reshape(S, -1)
            order = np.argsort(c, axis=1)
            cs = np.cumsum(np.take_along_axis(wts, order, axis=1), axis=1)
            pos = np.argmax(cs >= csl - 1e-12, axis=1)
            out[:, t] = np.take_along_axis(c, order, axis=1)[np.arange(S), pos]
        return mu + out
    raise ValueError(policy)


def order_up_to_levels(policy: str, csl: float, L: int, R: int, hist, F, actual, window: int = 56):
    """Periodic-review (R, S) order-up-to levels; protection interval = L + R days.
    static_RS: S = d (L+R) + z sigma_d sqrt(L+R);  fc_emp_RS: S_t = mu_t^{L+R} + CSL-quantile of
    past realised (L+R)-day errors. Requires L + R <= forecast horizon."""
    P = L + R
    if policy == "static_RS":
        s = hist.mean(1) * P + z_for_csl(csl) * hist.std(1) * np.sqrt(P)
        return np.repeat(s[:, None], F.shape[1], axis=1)
    if policy == "fc_emp_RS":
        mu, ltd = lead_time_sums(F, actual, P)
        E = realised_errors(mu, ltd, P)
        q = rolling_error_quantile(E, csl, window, 28, fallback=z_for_csl(csl) * hist.std(1) * np.sqrt(P))
        return mu + q
    raise ValueError(policy)
