import numpy as np

from iro.experiment import lead_time_sums, realised_errors, reorder_levels, rolling_error_quantile


def _toy(S=3, T=80, seed=0):
    rng = np.random.default_rng(seed)
    actual = rng.poisson(10, size=(S, T + 7)).astype(float)
    F = np.stack([actual[:, 1 + h : T + 1 + h] for h in range(7)], axis=2) + 1.0  # biased oracle
    hist = rng.poisson(10, size=(S, 100)).astype(float)
    return actual, F, hist


def test_lead_time_sum_definitions():
    actual, F, _ = _toy()
    mu, ltd = lead_time_sums(F, actual, 3)
    d = 10
    assert np.allclose(ltd[:, d], actual[:, d + 1 : d + 4].sum(1))
    assert np.allclose(mu[:, d], ltd[:, d] + 3.0)  # +1 bias per day


def test_errors_are_known_only_after_lead_time():
    actual, F, _ = _toy()
    L = 3
    mu, ltd = lead_time_sums(F, actual, L)
    E = realised_errors(mu, ltd, L)
    assert np.isnan(E[:, :L]).all()
    t = 20
    # error stored at t belongs to origin t-L, whose demand window ends at day t
    assert np.allclose(E[:, t], ltd[:, t - L] - mu[:, t - L])


def test_levels_do_not_use_future_demand():
    actual, F, hist = _toy()
    t = 50
    a = reorder_levels("fc_empirical", 0.9, 3, hist, F, actual)
    actual2 = actual.copy()
    actual2[:, t + 1 :] += 1000  # change only realised demand after day t
    a2 = reorder_levels("fc_empirical", 0.9, 3, hist, F, actual2)
    assert np.allclose(a[:, : t + 1], a2[:, : t + 1])


def test_empirical_quantile_corrects_bias():
    actual, F, hist = _toy(T=120)
    s = reorder_levels("fc_empirical", 0.5, 3, hist, F, actual)
    mu, _ = lead_time_sums(F, actual, 3)
    # forecast over-predicts by exactly 3 per lead time -> median error = -3 once enough history
    assert np.allclose((s - mu)[:, 100], -3.0)


def test_rolling_quantile_min_periods():
    E = np.full((1, 40), np.nan)
    E[:, 3:] = 1.0
    q = rolling_error_quantile(E, 0.9, window=56, min_periods=28, fallback=7.0)
    assert q[0, 10] == 7.0 and q[0, 39] == 1.0
