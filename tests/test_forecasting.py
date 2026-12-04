"""Temporal, model and aggregation checks on synthetic fixtures."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    Baseline, FEATURES, accounting_scenario, aggregate, generate, make_panel,
    origin_features, partitions, predict, samples, split_samples,
)
from src.train import candidate_models, fitted, metrics


@pytest.fixture
def panel():
    return pd.DataFrame({
        "CourseID": "C1", "Week": pd.date_range("2025-01-01", periods=48, freq="7D"),
        "Demand": np.arange(1, 49), "Revenue": np.arange(1, 49) * 20.0,
        "CourseCategory": "Examples", "CourseType": "Paid", "CourseLevel": "Test level",
    })


def test_no_zeros_before_first_observation(panel):
    tx = pd.DataFrame({"CourseID": ["C1", "C1"], "Week": pd.to_datetime(["2025-01-08", "2025-01-22"]),
                       "Amount": [20, 40]})
    built = make_panel(tx, panel[["CourseID", "CourseCategory", "CourseType", "CourseLevel"]].drop_duplicates())
    assert built.Week.min() == pd.Timestamp("2025-01-08")
    assert built.Demand.tolist() == [1, 0, 1]
    assert built.Revenue.tolist() == [20, 0, 40]


@pytest.mark.parametrize("horizon", [1, 2])
def test_features_precede_target_for_each_horizon(panel, horizon):
    frame = samples(panel, horizon)
    row = frame.iloc[4]
    assert row.lag_demand == 5
    assert row.demand_4w == np.mean([2, 3, 4, 5])
    assert row.mean_revenue == 60
    assert row.realized_amount == 20
    assert row.Demand == 5 + horizon
    poisoned = panel.copy()
    poisoned.loc[poisoned.Week.gt(row.Origin), ["Demand", "Revenue"]] = 999999
    candidate = samples(poisoned, horizon).iloc[4]
    pd.testing.assert_series_equal(candidate[FEATURES], row[FEATURES])


def test_chronological_split_embargo(panel):
    for horizon in (1, 2):
        train, validation, test = split_samples(samples(panel, horizon), partitions(panel), horizon)
        assert train.Week.max() <= validation.Origin.min()
        assert validation.Week.max() <= test.Origin.min()
        assert train.Week.max() < validation.Week.min() < test.Week.min()


def test_preprocessing_unseen_categories_missing_and_joblib(panel, tmp_path):
    rows = samples(panel, 1)
    _, model, _ = next(value for value in candidate_models("Demand") if value[0] == "Ridge α=10")
    training = rows.iloc[:20].copy()
    training.loc[0, "lag_revenue"] = np.nan
    training.loc[1, "CourseLevel"] = pd.NA
    pipeline = fitted(model, training, "Demand")
    new = rows.tail(2).assign(CourseCategory="Unseen", CourseLevel=None, lag_demand=np.nan)
    expected = predict(pipeline, new, "Demand")
    path = tmp_path / "synthetic.joblib"
    joblib.dump(pipeline, path)
    assert np.isfinite(expected).all() and (expected >= 0).all()
    np.testing.assert_allclose(predict(joblib.load(path), new, "Demand"), expected)


def test_forecast_reconciliation_and_dates(panel):
    names = {key: {target: Baseline("Historical weekly mean", target) for target in ("Demand", "Revenue")}
             for key in (1, 2)}
    forecast = generate(panel, names)
    assert forecast.Horizon.tolist() == [1, 2]
    assert forecast.Week.min() - panel.Week.max() == pd.Timedelta(days=7)
    categories = aggregate(forecast, ["CourseCategory"])
    platform = aggregate(forecast, [])
    np.testing.assert_allclose(platform.Revenue, categories.Revenue)
    assert origin_features(panel).iloc[-1].lag_demand == 48


def test_scenario_baseline_and_zero_denominator():
    assert accounting_scenario(4, 20, 5, 5)["Revenue"] == 20
    assert accounting_scenario(4, 20, 5, 7)["Revenue"] == 28
    assert accounting_scenario(4, 0, 0, 7)["Relative change"] is None
    assert metrics(np.zeros(2), np.ones(2))["WAPE"] is None
    assert metrics(np.zeros(2), np.ones(2))["R²"] is None
