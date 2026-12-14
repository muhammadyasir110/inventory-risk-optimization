from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
FC = Path(__file__).resolve().parents[2] / "retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz"


@pytest.mark.skipif(not FC.exists(), reason="needs locally generated forecasts (Kaggle data not redistributed)")
def test_app_runs_without_exception():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
