"""v0.6 tests: cost decomposition used by the block bootstrap and the committed v0.6 result table."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iro.simulator import SimConfig, kpis, simulate

ROOT = Path(__file__).resolve().parents[1]


def test_block_cost_equals_kpi_total_cost():
    """bootstrap_v06 rebuilds total cost from weekly block sums of on-hand, order count and lost units;
    with unit weights this must equal kpis()['total_cost'] (no expediting)."""
    rng = np.random.default_rng(0)
    D = rng.poisson(5, size=(6, 80)).astype(float)
    cfg = SimConfig(lead_time_pmf={2: 0.5, 3: 0.5}, warmup_days=10, seed=3, holding_cost=0.01, order_cost=20, shortage_cost=1)
    r = simulate(D, np.full(6, 12.0), np.full(6, 25.0), cfg)
    w = slice(10, None)
    blk = (np.arange(10, 80) - 10) // 7
    parts = [x[:, w] for x in (r.on_hand, (r.orders > 0).astype(float), r.lost)]
    sums = [np.stack([p[:, blk == b].sum(1) for b in range(blk.max() + 1)], 1).sum() for p in parts]
    cost = 0.01 * sums[0] + 20 * sums[1] + 1 * sums[2]
    assert cost == pytest.approx(kpis(r, cfg)["total_cost"], rel=1e-12)


def test_v06_table_consistency():
    d = pd.read_csv(ROOT / "reports/v06_cost_and_source_bootstrap.csv")
    assert len(d) == 80
    assert set(d.scheme) == {"sf_week", "iid"}
    assert ((d.lo <= d.point) & (d.point <= d.hi)).all()
    assert d.data_origin.str.contains("simulated").all()
    head = d.query("scheme=='sf_week' and contrast=='policy_vs_static' and scenario=='det3' "
                   "and policy=='fc_normal' and fill_target==0.99")
    inv = head[head.metric == "inventory_reduction"].iloc[0]
    cost = head[head.metric == "cost_reduction"].iloc[0]
    assert inv.point == pytest.approx(0.379, abs=2e-3)
    assert cost.point == pytest.approx(0.201, abs=2e-3)
    assert cost.lo > 0
