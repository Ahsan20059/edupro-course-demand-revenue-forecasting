"""Create a standalone Streamlit build from an explicit aggregate allowlist."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import FORECASTS, METRICS, PROCESSED, ROOT, dump

METRIC_FIELDS = ("Horizon", "Target", "Model", "Period", "MAE", "RMSE", "R²", "WAPE", "Bias")
MIN_COURSES_PER_CATEGORY = 5
MIN_ACTIVE_COURSES_PER_WEEK = 3


def export(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new directory: {destination}")
    courses = pd.read_csv(PROCESSED / "courses.csv")
    activity = pd.read_csv(PROCESSED / "activity.csv", usecols=["CourseID", "Week", "Amount"])
    forecast = pd.read_csv(FORECASTS / "category.csv")
    if courses.groupby("CourseCategory").CourseID.size().min() < MIN_COURSES_PER_CATEGORY:
        raise ValueError("Category-level release requires at least five courses per category.")
    catalog = courses.groupby("CourseCategory", as_index=False).agg(
        Courses=("CourseID", "size"), **{"Average listed price": ("CoursePrice", "mean")}
    )
    history = activity.merge(courses[["CourseID", "CourseCategory"]], on="CourseID", validate="many_to_one")
    grouped = history.groupby(["Week", "CourseCategory"], as_index=False)
    if grouped.CourseID.nunique().CourseID.min() < MIN_ACTIVE_COURSES_PER_WEEK:
        raise ValueError("Weekly category rows do not meet the demo minimum-count rule.")
    weekly = grouped.Amount.agg(Revenue="sum", Demand="size")
    validation = pd.read_csv(METRICS / "comparison.csv")
    backtest = pd.read_csv(METRICS / "backtest.csv")
    backtest = backtest.loc[backtest.Period.eq("Test")].groupby(
        ["Week", "CourseCategory", "Horizon", "Target", "Model", "Period"], as_index=False
    )[["Actual", "Predicted"]].sum()
    importance = pd.read_csv(METRICS / "importance.csv")
    evaluation = json.loads((METRICS / "evaluation.json").read_text())
    full_quality = json.loads((PROCESSED / "quality.json").read_text())["quality"]
    checks = ["duplicate_transaction_ids", "invalid_dates", "negative_amounts", "zero_price_courses", "joined_transactions"]
    quality = {"quality": {key: full_quality[key] for key in checks}}
    results = [{field: row[field] for field in ("target", "horizon", "selected", "splits", "test", "validation")}
               for row in evaluation["results"]]
    destination.mkdir(parents=True)
    data = destination / "demo"
    data.mkdir()
    for name, frame in {"weekly": weekly, "forecast": forecast, "catalog": catalog,
                        "comparison": validation[list(METRIC_FIELDS)], "backtest": backtest,
                        "importance": importance}.items():
        frame.to_csv(data / f"{name}.csv", index=False)
    shutil.copy2(METRICS / "expanding_backtest.csv", data / "expanding_backtest.csv")
    dump(data / "manifest.json", {"quality": quality, "results": results})
    for filename in ["app.py", ".gitignore"]:
        shutil.copy2(ROOT / filename, destination / filename)
    for directory in ["assets", ".streamlit", "pages"]:
        shutil.copytree(ROOT / directory, destination / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "secrets.toml"))
    app_src = destination / "src"
    app_src.mkdir()
    for filename in ["__init__.py", "dashboard.py", "data.py", "forecasting.py"]:
        shutil.copy2(ROOT / "src" / filename, app_src / filename)
    package_names = {"streamlit", "pandas", "numpy", "plotly", "joblib"}
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    (destination / "requirements.txt").write_text("\n".join(line for line in requirements if line.split("==")[0] in package_names) + "\n")
    (destination / "README.md").write_text(
        "# EduPro Insights · Aggregate demo\n\n"
        "Run with Python 3.12, install `requirements.txt`, and launch `streamlit run app.py`.\n\n"
        "Category-week aggregates and summary diagnostics power this standalone demo. The original workbook, identifiers, names, contact details, transaction-level rows and fitted models are omitted. Confirm publication rights for the derived business aggregates before sharing this build. Use `app.py` as the Community Cloud entry point.\n"
    )
    print(f"Aggregate demo written to {destination}")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", nargs="?", type=Path, default=ROOT / "deployment-build")
    export(parser.parse_args().destination)
