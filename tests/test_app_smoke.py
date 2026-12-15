"""Headless smoke tests of the Streamlit app in both modes."""
import os
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
REPORTS = Path(__file__).resolve().parents[1] / "reports/v03_policy_runs.csv"


def _run(public: bool):
    from streamlit.testing.v1 import AppTest
    old = os.environ.get("IRO_PUBLIC_MODE")
    os.environ["IRO_PUBLIC_MODE"] = "1" if public else "0"
    try:
        return AppTest.from_file(str(APP), default_timeout=180).run()
    finally:
        if old is None:
            os.environ.pop("IRO_PUBLIC_MODE", None)
        else:
            os.environ["IRO_PUBLIC_MODE"] = old


@pytest.mark.skipif(not REPORTS.exists(), reason="needs generated reports/")
def test_public_mode_runs_without_exception():
    at = _run(public=True)
    assert not at.exception, at.exception
    assert any("SIMULATED" in e.value for e in at.error)


@pytest.mark.skipif(not (REPORTS.parents[2] / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz").exists(),
                    reason="needs locally generated Kaggle-derived forecasts")
def test_full_mode_runs_without_exception():
    at = _run(public=False)
    assert not at.exception, at.exception
