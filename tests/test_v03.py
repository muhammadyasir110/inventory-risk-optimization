import numpy as np
import pytest

from iro.experiment import lead_time_sums_frac, order_up_to_levels, reorder_levels_lt
from iro.simulator import SimConfig, kpis, lead_time_moments, lead_time_support, simulate


def test_lead_time_pmf_moments_and_validation():
    cfg = SimConfig(lead_time_pmf={3: 0.7, 5: 0.2, 7: 0.1})
    m, s = lead_time_moments(cfg)
    assert m == pytest.approx(3.8) and s == pytest.approx(np.sqrt(0.7 * 0.64 + 0.2 * 1.44 + 0.1 * 10.24))
    with pytest.raises(ValueError):
        lead_time_support(SimConfig(lead_time_pmf={0: 1.0}))


def test_common_random_numbers_across_policies():
    D = np.full((5, 60), 10.0)
    cfg = SimConfig(lead_time_pmf={2: 0.5, 6: 0.5}, seed=7)
    a = simulate(D, np.full(5, 1e6), 10.0, cfg)  # orders every day
    b = simulate(D * 2, np.full(5, 1e6), 7.0, cfg)  # different policy, same seed
    # an order placed on day t arrives on the same day for both runs
    ta = [np.nonzero(a.receipts[i])[0][:5] for i in range(5)]
    tb = [np.nonzero(b.receipts[i])[0][:5] for i in range(5)]
    assert all(np.array_equal(x, y) for x, y in zip(ta, tb))


def test_periodic_review_orders_up_to_level_on_review_days_only():
    D = np.random.default_rng(0).poisson(5, size=(3, 40)).astype(float)
    S = np.full((3, 40), 60.0)
    r = simulate(D, np.zeros(3), 1.0, SimConfig(lead_time_mean=2, initial_inventory=30), order_up_to=S, review_period=4)
    days = np.nonzero(r.orders.sum(0))[0]
    assert (days % 4 == 0).all()
    t = days[1]
    assert np.allclose(r.position[:, t][r.orders[:, t] > 0], 60.0)
    assert np.allclose(r.sales + r.lost, r.demand)


def test_expedite_arrives_next_day_and_is_costed():
    D = np.full((2, 10), 5.0)
    cfg = SimConfig(initial_inventory=0, expedite_cost=9.0)
    r = simulate(D, np.full(2, -1.0), 1.0, cfg, expedite_fn=lambda t, st: np.where(t == 3, 20.0, 0.0) * np.ones(2))
    assert np.allclose(r.receipts[:, 4], 20.0) and r.lost[:, 4].sum() == 0
    k = kpis(r, cfg)
    assert k["n_expedites"] == 2 and k["expedite_cost"] == 18.0


def _toy(S=4, T=120, seed=1):
    rng = np.random.default_rng(seed)
    actual = rng.poisson(10, size=(S, T + 7)).astype(float)
    F = np.full((S, T, 7), 10.0)
    hist = rng.poisson(10, size=(S, 100)).astype(float)
    return actual, F, hist


def test_fractional_lead_time_sum():
    actual, F, _ = _toy()
    mu, ltd = lead_time_sums_frac(F, actual, 2.5)
    assert np.allclose(mu, 25.0)
    assert ltd[0, 5] == pytest.approx(actual[0, 6] + actual[0, 7] + 0.5 * actual[0, 8])


def test_lt_aware_levels_increase_with_lead_time_variance():
    actual, F, hist = _toy()
    det = reorder_levels_lt("fc_normal_lt", 0.95, [3], [1.0], hist, F, actual)
    var = reorder_levels_lt("fc_normal_lt", 0.95, [1, 3, 5], [1 / 3] * 3, hist, F, actual)
    assert (var[:, 60:] > det[:, 60:]).all()
    se = reorder_levels_lt("static_lt", 0.95, [1, 3, 5], [1 / 3] * 3, hist, F, actual)
    sd = reorder_levels_lt("static_lt", 0.95, [3], [1.0], hist, F, actual)
    assert (se > sd).all()


def test_empirical_lt_quantile_matches_bruteforce_and_is_past_only():
    actual, F, hist = _toy()
    k, p = [2, 4], [0.5, 0.5]
    s = reorder_levels_lt("fc_emp_lt", 0.9, k, p, hist, F, actual)
    a2 = actual.copy()
    a2[:, 81:] += 500
    s2 = reorder_levels_lt("fc_emp_lt", 0.9, k, p, hist, F, a2)
    assert np.allclose(s[:, :81], s2[:, :81])
    mu, ltd = lead_time_sums_frac(F, actual, 3.0)
    E = (ltd - mu)
    t, i = 80, 2
    e = E[i, t - 56 - 3 : t - 3]
    cand = np.sort(np.concatenate([e - 10.0, e + 10.0]))  # dhat = 10, l - L = -1, +1
    assert s[i, t] - mu[i, t] == pytest.approx(cand[int(np.ceil(0.9 * len(cand))) - 1])


def test_order_up_to_static_formula():
    actual, F, hist = _toy()
    S = order_up_to_levels("static_RS", 0.5, 3, 4, hist, F, actual)
    assert np.allclose(S[:, 0], hist.mean(1) * 7)


def test_expedite_state_exposes_current_and_history_separately():
    D = np.full((3, 12), 4.0)
    seen = {}

    def fn(t, st):
        seen[t] = (st["on_hand"].shape, st["hist"]["lost"].shape, float(st["on_hand"][0]))
        return np.zeros(3)

    r = simulate(D, np.full(3, 8.0), 10.0, SimConfig(initial_inventory=20), expedite_fn=fn)
    assert seen[5][0] == (3,) and seen[5][1] == (3, 12)
    assert seen[5][2] == r.on_hand[0, 5]
