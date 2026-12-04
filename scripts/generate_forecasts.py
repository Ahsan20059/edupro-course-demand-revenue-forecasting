from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import joblib
import numpy as np

from src.data import FORECASTS, METRICS, MODELS, dump, load
from src.forecasting import aggregate, generate, make_panel


def run():
    courses, _, rows, profile = load()
    evaluation = json.loads((METRICS / "evaluation.json").read_text())
    if profile["source_sha256"] != evaluation["source_sha256"]:
        raise ValueError("The source workbook changed. Retrain before generating forecasts.")
    panel = make_panel(rows, courses)
    forecast = generate(panel, joblib.load(MODELS / "weekly.joblib"))
    categories = aggregate(forecast, ["CourseCategory"])
    platform = aggregate(forecast, [])
    np.testing.assert_allclose(categories.groupby("Horizon").Revenue.sum(), platform.Revenue)
    np.testing.assert_allclose(forecast.groupby("Horizon").Demand.sum(), platform.Demand)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(FORECASTS / "course.csv", index=False)
    categories.to_csv(FORECASTS / "category.csv", index=False)
    platform.to_csv(FORECASTS / "platform.csv", index=False)
    dump(FORECASTS / "manifest.json", {"source_sha256": profile["source_sha256"]})
    print(platform.to_string(index=False))


if __name__ == "__main__":
    run()
