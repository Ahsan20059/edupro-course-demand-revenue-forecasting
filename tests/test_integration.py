"""Integration checks against the generated local artifacts."""
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data import FORECASTS, PROCESSED, ROOT
from scripts.export_demo import export
from src import reporting

pytestmark = pytest.mark.skipif(not (FORECASTS / "manifest.json").is_file(), reason="Generate the local artifacts first")


def test_local_dashboard_overview():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert app.title[0].value == "Overview"
    assert len(app.selectbox) == 2
    app.selectbox[1].select(1).run()
    assert not app.exception


def test_report_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "DOCS", tmp_path)
    reporting.run()
    for name in ["research_paper", "executive_summary"]:
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF")
    text = (tmp_path / "research_report.md").read_text()
    assert "911,323.47" in text and "Random forest" in text


def test_export_excludes_private_columns_and_reconciles(tmp_path):
    destination = export(tmp_path / "public")
    public = pd.read_csv(destination / "demo/weekly.csv")
    checks = json.loads((PROCESSED / "quality.json").read_text())["quality"]
    assert public.Demand.sum() == checks["joined_transactions"]
    assert public.Revenue.sum() == pytest.approx(checks["joined_revenue"])
    forbidden = {"CourseID", "TeacherID", "UserID", "CourseName", "TeacherName", "UserName", "Email", "PaymentMethod"}
    for data in (destination / "demo").glob("*.csv"):
        assert not forbidden.intersection(pd.read_csv(data, nrows=0).columns)
    assert not list(destination.rglob("*.xlsx"))
    assert not list(destination.rglob("*.joblib"))
