"""The tracked snapshot supports an anonymous, workbook-free deployment."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import dashboard
from src.data import ROOT


def test_public_app_requires_only_aggregate_payload(monkeypatch):
    monkeypatch.setattr(dashboard, "PUBLIC", True)
    dashboard.read_context.clear()
    try:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        assert not app.exception and not app.error
        assert app.title[0].value == "Overview"
        assert app.selectbox[1].value == 2
        app.selectbox[1].select(1).run()
        assert not app.exception and not app.error
        ctx = dashboard.read_context()
        assert ctx.activity.empty and ctx.teachers.empty
        assert ctx.history.Demand.sum() == 10000
        assert ctx.history.Revenue.sum() == pytest.approx(911323.47)
        assert ctx.forecast.Revenue.sum() == pytest.approx(35513.09565)
    finally:
        dashboard.read_context.clear()


def test_public_data_schemas_are_allowlisted():
    schemas = {
        "weekly": "Week,CourseCategory,Revenue,Demand",
        "forecast": "Week,Horizon,CourseCategory,Demand,Revenue",
        "catalog": "CourseCategory,Courses,Average listed price",
        "comparison": "Horizon,Target,Model,Period,MAE,RMSE,R²,WAPE,Bias",
        "backtest": "Week,CourseCategory,Horizon,Target,Model,Period,Actual,Predicted",
        "importance": "Horizon,Target,Feature,MAE increase,Shuffle SD",
        "expanding_backtest": "Horizon,Target,Model,Origin,Week,Training rows,MAE,RMSE,R²,WAPE,Bias",
    }
    for name, columns in schemas.items():
        assert pd.read_csv(ROOT / "demo" / f"{name}.csv", nrows=0).columns.tolist() == columns.split(",")


def test_legacy_cloud_entry_works_without_joblib(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "joblib", None)
    monkeypatch.setattr(dashboard, "PUBLIC", True)
    dashboard.read_context.clear()
    try:
        entry = ROOT / "pages" / "scenario_simulator.py"
        app = AppTest.from_file(str(entry), default_timeout=20).run()
        assert not app.exception and not app.error
        assert app.title[0].value == "Overview"
        assert any("Aggregate demo" in item.value for item in app.sidebar.caption)
    finally:
        dashboard.read_context.clear()
