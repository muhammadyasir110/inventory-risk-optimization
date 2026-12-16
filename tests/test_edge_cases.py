"""Edge cases, invalid inputs and determinism (added in the v0.4 test audit)."""
import numpy as np
import pytest

from iro.experiment import lead_time_sums_frac, order_up_to_levels, reorder_levels, reorder_levels_lt
from iro.policies import eoq, k_for_fill_rate, z_for_csl
from iro.risk import build_risk_dataset
from iro.simulator import SimConfig, kpis, simulate


def _D(S=4, T=80, seed=0):
    return np.random.default_rng(seed).poisson(6, size=(S, T)).astype(float)


@pytest.mark.parametrize("kw", [dict(holding_cost=-0.1), dict(order_cost=-1), dict(shortage_cost=-1),
                                dict(lead_time_mean=0), dict(lead_time_jitter=-1), dict(warmup_days=-1),
                                dict(expedite_cost=-5)])
def test_simconfig_rejects_invalid_parameters(kw):
    with pytest.raises(ValueError):
        SimConfig(**kw)


def test_kpis_reject_warmup_beyond_horizon():
    D = _D(T=30)
    cfg = SimConfig(warmup_days=30)
    r = simulate(D, np.full(4, 10.0), 20.0, cfg)
    with pytest.raises(ValueError):
        kpis(r, cfg)


def test_simulation_is_deterministic_given_seed_and_differs_across_seeds():
    D = _D()
    pmf = {1: 0.5, 6: 0.5}
    a = simulate(D, np.full(4, 15.0), 20.0, SimConfig(lead_time_pmf=pmf, seed=11))
    b = simulate(D, np.full(4, 15.0), 20.0, SimConfig(lead_time_pmf=pmf, seed=11))
    c = simulate(D, np.full(4, 15.0), 20.0, SimConfig(lead_time_pmf=pmf, seed=12))
    assert np.array_equal(a.on_hand, b.on_hand) and np.array_equal(a.lost, b.lost)
    assert not np.array_equal(a.receipts, c.receipts)


def test_reorder_level_shape_mismatch_and_nan_demand_rejected():
    with pytest.raises(ValueError):
        simulate(np.full((2, 5), np.nan), np.zeros(2), 1.0, SimConfig())
    with pytest.raises((ValueError, IndexError)):
        simulate(_D(S=3), np.zeros((4, 80)), 1.0, SimConfig())


def test_policy_input_validation():
    with pytest.raises(ValueError):
        eoq(100, 10, 0)
    with pytest.raises(ValueError):
        z_for_csl(0.0)
    with pytest.raises(ValueError):
        k_for_fill_rate(1.0, 10, 2)
    assert k_for_fill_rate(0.9, 10, 0) == 0.0


def test_experiment_guards():
    rng = np.random.default_rng(0)
    A = rng.poisson(5, (2, 60)).astype(float)
    F = np.full((2, 50, 7), 5.0)
    H = rng.poisson(5, (2, 40)).astype(float)
    with pytest.raises(ValueError):
        lead_time_sums_frac(F, A, 7.5)  # beyond the 7-day forecast horizon
    with pytest.raises(ValueError):
        order_up_to_levels("fc_emp_RS", 0.9, 4, 4, H, F, A)  # L + R = 8 > 7
    with pytest.raises(ValueError):
        reorder_levels("nonsense", 0.9, 3, H, F, A)
    with pytest.raises(ValueError):
        reorder_levels_lt("nonsense", 0.9, [3], [1.0], H, F, A)


def test_risk_dataset_label_horizon_must_fit():
    r = simulate(_D(T=40), np.full(4, 10.0), 20.0, SimConfig())
    with pytest.raises(ValueError):
        build_risk_dataset(r, k=7, start=35)  # no day has a full 7-day label window
