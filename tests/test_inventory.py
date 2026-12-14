import copy

import numpy as np
import pytest
from scipy.stats import norm

from iro.forecast_policies import forecast_aware_level, rolling_error_sigma, static_level
from iro.policies import (
    eoq,
    eoq_total_cost,
    k_for_fill_rate,
    lead_time_demand_std,
    normal_loss,
    reorder_point,
    safety_stock_csl,
    sq_parameters,
)
from iro.risk import build_risk_dataset
from iro.simulator import SimConfig, kpis, simulate


# ---------- closed forms ----------
def test_eoq_textbook_value():
    assert eoq(1200, 100, 6) == pytest.approx(200.0)


def test_eoq_minimises_cost():
    Qs = np.linspace(50, 400, 3501)
    c = eoq_total_cost(Qs, 1200, 100, 6)
    assert Qs[np.argmin(c)] == pytest.approx(200.0, abs=0.2)


def test_safety_stock_and_rop():
    assert lead_time_demand_std(2.0, 4) == pytest.approx(4.0)
    assert lead_time_demand_std(2.0, 4, mean_d=10, sigma_lead_time=1) == pytest.approx(np.sqrt(16 + 100))
    ss = safety_stock_csl(0.95, 2.0, 4)
    assert ss == pytest.approx(norm.ppf(0.95) * 4.0)
    assert reorder_point(10, 4, ss) == pytest.approx(40 + ss)
    with pytest.raises(ValueError):
        safety_stock_csl(1.0, 2.0, 4)


def test_fill_rate_factor_solves_loss_equation():
    Q, sig, beta = 100.0, 30.0, 0.98
    k = k_for_fill_rate(beta, Q, sig)
    assert sig * normal_loss(k) == pytest.approx((1 - beta) * Q, rel=1e-6)


def test_sq_parameters_shapes():
    s, Q, ss = sq_parameters(np.array([10.0, 0.5]), np.array([3.0, 1.0]), 3, 50, 0.01)
    assert s.shape == Q.shape == (2,) and (Q >= 1).all() and (ss > 0).all()


# ---------- simulator invariants ----------
def _rand_demand(S=20, T=200, seed=0):
    return np.random.default_rng(seed).poisson(8, size=(S, T)).astype(float)


def test_balance_identities():
    D = _rand_demand()
    cfg = SimConfig(lead_time_mean=3, lead_time_jitter=1, seed=3)
    r = simulate(D, np.full(D.shape[0], 30.0), 60.0, cfg)
    assert np.allclose(r.sales + r.lost, r.demand)
    oh0 = 30.0 + 60.0
    assert np.allclose(r.on_hand[:, -1], oh0 + r.receipts.sum(1) - r.sales.sum(1))
    assert (r.on_hand >= -1e-9).all()
    k = kpis(r, cfg)
    assert 0 <= k["fill_rate"] <= 1 and 0 <= k["cycle_service_level"] <= 1


def test_deterministic_demand_no_stockout():
    D = np.full((3, 100), 10.0)
    cfg = SimConfig(lead_time_mean=3)
    r = simulate(D, np.full(3, 30.0), 50.0, cfg)
    assert r.lost.sum() == 0
    assert kpis(r, cfg)["fill_rate"] == 1.0


def test_no_reorder_runs_out():
    D = np.full((1, 20), 5.0)
    cfg = SimConfig(initial_inventory=12)
    r = simulate(D, np.full(1, -1.0), 10.0, cfg)
    assert r.sales.sum() == 12 and r.lost.sum() == 100 - 12
    assert r.orders.sum() == 0


def test_higher_csl_never_lowers_fill_rate():
    D = _rand_demand(S=50, T=365, seed=7)
    mu, sd = D[:, :60].mean(1), D[:, :60].std(1)
    frs = []
    for csl in (0.5, 0.8, 0.95, 0.99):
        s, Q, _ = sq_parameters(mu, sd, 3, 50, 0.01, csl=csl)
        cfg = SimConfig(lead_time_mean=3, seed=1, warmup_days=30)
        frs.append(kpis(simulate(D, s, Q, cfg), cfg)["fill_rate"])
    assert all(a <= b + 1e-12 for a, b in zip(frs, frs[1:]))


def test_input_validation():
    with pytest.raises(ValueError):
        simulate(-np.ones((1, 5)), np.zeros(1), 1.0, SimConfig())
    with pytest.raises(ValueError):
        simulate(np.ones((1, 5)), np.zeros(1), 0.0, SimConfig())


# ---------- forecast-aware levels ----------
def test_forecast_aware_equals_static_when_forecast_is_history():
    mu_d, sd_d, L, T = np.array([10.0]), np.array([2.0]), 4, 5
    st = static_level(mu_d, sd_d, L, 0.9, T)
    fa = forecast_aware_level(np.full((1, T), 40.0), np.full((1, T), 4.0), 0.9)
    assert np.allclose(st, fa)


def test_rolling_sigma_is_past_only():
    e = np.random.default_rng(0).normal(size=(2, 100))
    a = rolling_error_sigma(e, 20, 10)
    e2 = e.copy()
    e2[:, 60:] = 1e6
    b = rolling_error_sigma(e2, 20, 10)
    assert np.allclose(a[:, :61], b[:, :61], equal_nan=True)


# ---------- risk dataset ----------
def test_risk_features_past_only_and_label_definition():
    D = _rand_demand(S=10, T=120, seed=2)
    cfg = SimConfig(lead_time_mean=4, seed=0)
    r = simulate(D, np.full(10, 25.0), 40.0, cfg)
    ds = build_risk_dataset(r, k=7, start=28)
    t0 = 60
    r2 = copy.deepcopy(r)
    for a in ("on_hand", "position", "demand", "sales", "lost"):
        getattr(r2, a)[:, t0 + 1 :] = 123.0
    ds2 = build_risk_dataset(r2, k=7, start=28)
    feats = [c for c in ds.columns if c not in ("y",)]
    a = ds[ds.t == t0][feats].reset_index(drop=True)
    b = ds2[ds2.t == t0][feats].reset_index(drop=True)
    assert a.equals(b)
    row = ds[(ds.t == t0) & (ds.sku == 3)].iloc[0]
    assert row["y"] == int(r.lost[3, t0 + 1 : t0 + 8].sum() > 0)
    assert (ds["data_origin"] == "simulated").all()
