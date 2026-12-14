r"""Closed-form inventory quantities (textbook results; see docs/METHODS.md).

Notation (per SKU, per day):
    D  annual demand (units/yr)          d   mean daily demand
    S  fixed ordering cost per order     sigma_d  std of daily demand
    H  holding cost per unit per year    L   lead time (days), sigma_L its std
    z  standard-normal quantile for the target cycle service level (CSL)

EOQ                 Q* = sqrt(2 D S / H)
Lead-time demand    mu_L = d L,  sigma_L^D = sqrt(L sigma_d^2 + d^2 sigma_L^2)
Safety stock (CSL)  SS = z * sigma_L^D,  z = Phi^{-1}(CSL)
Reorder point       s  = mu_L + SS
Fill-rate target    choose k with sigma_L^D * G(k) = (1 - beta) Q,
                    G(k) = phi(k) - k (1 - Phi(k))  (standard normal loss)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def eoq(annual_demand, order_cost, holding_cost_per_unit_year):
    D, S, H = (np.asarray(x, dtype=float) for x in (annual_demand, order_cost, holding_cost_per_unit_year))
    if np.any(H <= 0) or np.any(S < 0) or np.any(D < 0):
        raise ValueError("require H > 0, S >= 0, D >= 0")
    return np.sqrt(2.0 * D * S / H)


def eoq_total_cost(Q, annual_demand, order_cost, holding_cost_per_unit_year):
    """Annual ordering + cycle-stock holding cost (no safety stock)."""
    Q = np.asarray(Q, dtype=float)
    return annual_demand / Q * order_cost + Q / 2.0 * holding_cost_per_unit_year


def lead_time_demand_std(sigma_d, lead_time, mean_d=0.0, sigma_lead_time=0.0):
    sigma_d, L, d, sL = (np.asarray(x, dtype=float) for x in (sigma_d, lead_time, mean_d, sigma_lead_time))
    return np.sqrt(L * sigma_d**2 + d**2 * sL**2)


def z_for_csl(csl):
    csl = np.asarray(csl, dtype=float)
    if np.any((csl <= 0) | (csl >= 1)):
        raise ValueError("CSL must be in (0, 1)")
    return norm.ppf(csl)


def safety_stock_csl(csl, sigma_d, lead_time, mean_d=0.0, sigma_lead_time=0.0):
    return z_for_csl(csl) * lead_time_demand_std(sigma_d, lead_time, mean_d, sigma_lead_time)


def reorder_point(mean_d, lead_time, safety_stock):
    return np.asarray(mean_d, dtype=float) * np.asarray(lead_time, dtype=float) + safety_stock


def normal_loss(k):
    k = np.asarray(k, dtype=float)
    return norm.pdf(k) - k * (1.0 - norm.cdf(k))


def k_for_fill_rate(fill_rate: float, Q: float, sigma_ltd: float) -> float:
    """Safety factor k achieving expected fill rate beta for an (s,Q) policy
    with normal lead-time demand (backorder approximation)."""
    if not 0 < fill_rate < 1:
        raise ValueError("fill rate must be in (0, 1)")
    if sigma_ltd <= 0:
        return 0.0
    target = (1.0 - fill_rate) * Q / sigma_ltd
    f = lambda k: normal_loss(k) - target  # noqa: E731
    lo, hi = -5.0, 8.0
    if f(lo) < 0:  # even k = -5 over-delivers: no safety stock needed
        return lo
    if f(hi) > 0:
        return hi
    return float(brentq(f, lo, hi))


def sq_parameters(
    mean_d,
    sigma_d,
    lead_time,
    order_cost,
    holding_cost_per_unit_day,
    csl=0.95,
    sigma_lead_time=0.0,
    min_q=1.0,
):
    """Static (s, Q) from history: Q = EOQ (daily units), s = ROP at target CSL."""
    d = np.asarray(mean_d, dtype=float)
    Q = eoq(d * 365.0, order_cost, np.asarray(holding_cost_per_unit_day) * 365.0)
    Q = np.maximum(np.round(Q), min_q)
    ss = safety_stock_csl(csl, sigma_d, lead_time, d, sigma_lead_time)
    s = reorder_point(d, lead_time, ss)
    return s, Q, ss
