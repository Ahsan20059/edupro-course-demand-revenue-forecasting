"""Fit candidate pipelines, select on validation MAE and preserve held-out evidence."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import METRICS, MODELS, dump, prepare
from src.forecasting import (
    Baseline, CATEGORIES, FEATURES, HORIZONS, NUMERIC, TARGETS, make_panel,
    model_inputs, partitions, predict, samples, split_samples,
)

SEED = 42


def candidate_models(target):
    for name in ["Previous week", "Historical weekly mean"]:
        yield name, Baseline(name, target), {}
    specs = [
        ("Linear regression", LinearRegression, {}),
        ("Ridge α=10", Ridge, {"alpha": 10}),
        ("Ridge α=100", Ridge, {"alpha": 100}),
        ("Lasso α=0.01", Lasso, {"alpha": .01, "max_iter": 20000}),
        ("Lasso α=0.1", Lasso, {"alpha": .1, "max_iter": 20000}),
        ("Random forest depth 5", RandomForestRegressor, {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 12, "random_state": SEED, "n_jobs": 2}),
        ("Random forest depth 9", RandomForestRegressor, {"n_estimators": 100, "max_depth": 9, "min_samples_leaf": 12, "random_state": SEED, "n_jobs": 2}),
        ("Gradient boosting depth 2", GradientBoostingRegressor, {"n_estimators": 100, "max_depth": 2, "min_samples_leaf": 12, "loss": "huber", "random_state": SEED}),
        ("Gradient boosting depth 3", GradientBoostingRegressor, {"n_estimators": 100, "max_depth": 3, "min_samples_leaf": 12, "loss": "huber", "random_state": SEED}),
    ]
    for name, estimator, options in specs:
        numeric = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        categorical = make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                                    OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        transform = ColumnTransformer([("numeric", numeric, NUMERIC), ("catalog", categorical, CATEGORIES)])
        yield name, make_pipeline(transform, VarianceThreshold(), estimator(**options)), options


def fitted(model, frame, target):
    if isinstance(model, Baseline):
        return model
    return clone(model).fit(model_inputs(frame), frame[target])


def metrics(actual, estimated):
    denominator = np.abs(actual).sum()
    return {
        "MAE": float(mean_absolute_error(actual, estimated)),
        "RMSE": float(root_mean_squared_error(actual, estimated)),
        "R²": float(r2_score(actual, estimated, force_finite=False)) if len(actual) > 1 and np.var(actual) > 0 else None,
        "WAPE": float(np.abs(actual - estimated).sum() / denominator) if denominator else None,
        "Bias": float(np.mean(estimated - actual)),
    }


def permutation(model, frame, target):
    """Individual-feature stress tests; correlated columns can share credit."""
    rng = np.random.default_rng(SEED)
    baseline = metrics(frame[target], predict(model, frame, target))["MAE"]
    values = []
    for feature in FEATURES:
        losses = []
        for _ in range(12):
            shuffled = frame.copy()
            shuffled[feature] = rng.permutation(frame[feature].to_numpy())
            losses.append(mean_absolute_error(frame[target], predict(model, shuffled, target)) - baseline)
        values.append({"Feature": feature, "MAE increase": np.mean(losses), "Shuffle SD": np.std(losses)})
    return values


def coefficients(model):
    if isinstance(model, Baseline) or not hasattr(model[-1], "coef_"):
        return []
    names = model[0].get_feature_names_out()[model[1].get_support()]
    return [{"Feature": str(name), "Coefficient": float(value)} for name, value in zip(names, model[-1].coef_)]


def date_range(frame):
    return {"start": str(frame.Week.min().date()), "end": str(frame.Week.max().date()), "rows": len(frame)}


def run():
    courses, _, transactions, profile = prepare()
    panel = make_panel(transactions, courses)
    cutoff_end = panel.Week.max() + pd.Timedelta(days=6)
    if (transactions.TransactionDate.min().normalize() != panel.Week.min()
            or transactions.TransactionDate.max().normalize() != cutoff_end):
        raise ValueError("Source boundaries do not align with complete Wednesday–Tuesday weeks.")
    periods = partitions(panel)
    METRICS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    evidence, importance, results, models, comparators, expanding = [], [], [], {}, [], []
    for horizon in HORIZONS:
        all_rows = samples(panel, horizon)
        training, validation, test = split_samples(all_rows, periods, horizon)
        modeling = {"train": date_range(training), "validation": date_range(validation), "test": date_range(test)}
        train_corr = training[NUMERIC].corr().round(4)
        train_corr.to_csv(METRICS / f"training_feature_correlation_h{horizon}.csv")
        models[horizon] = {}
        for target in TARGETS:
            candidates = {}
            for name, estimator, params in candidate_models(target):
                model = fitted(estimator, training, target)
                validation_predictions = predict(model, validation, target)
                summary = metrics(validation[target], validation_predictions)
                candidates[name] = (estimator, params, summary)
                comparators.append({"Horizon": horizon, "Target": target, "Model": name, "Period": "Validation", **summary})
                rows = validation[["CourseID", "CourseCategory", "Week", "Origin", target]].rename(columns={target: "Actual"})
                evidence.append(rows.assign(Predicted=validation_predictions, Horizon=horizon, Target=target, Model=name, Period="Validation"))
            winner = min(candidates, key=lambda name: candidates[name][2]["MAE"])
            training_for_test = all_rows.loc[all_rows.Week.isin([*periods[0], *periods[1]])]
            holdout_model = fitted(candidates[winner][0], training_for_test, target)
            for name in dict.fromkeys([winner, "Previous week", "Historical weekly mean"]):
                model = holdout_model if name == winner else candidates[name][0]
                predicted = predict(model, test, target)
                comparators.append({"Horizon": horizon, "Target": target, "Model": name, "Period": "Test", **metrics(test[target], predicted)})
                rows = test[["CourseID", "CourseCategory", "Week", "Origin", target]].rename(columns={target: "Actual"})
                evidence.append(rows.assign(Predicted=predicted, Horizon=horizon, Target=target, Model=name, Period="Test"))
            for origin, row_group in test.groupby("Origin"):
                as_of_origin = all_rows.loc[all_rows.Week.le(origin)]
                rolling_model = fitted(candidates[winner][0], as_of_origin, target)
                expanding.append({"Horizon": horizon, "Target": target, "Model": winner, "Origin": origin,
                                  "Week": row_group.Week.iloc[0], "Training rows": len(as_of_origin),
                                  **metrics(row_group[target], predict(rolling_model, row_group, target))})
            for item in permutation(holdout_model, test, target):
                importance.append({"Horizon": horizon, "Target": target, **item})
            models[horizon][target] = fitted(candidates[winner][0], all_rows, target)
            results.append({"horizon": horizon, "target": target, "selected": winner,
                            "validation": candidates[winner][2],
                            "test": metrics(test[target], predict(holdout_model, test, target)),
                            "parameters": candidates[winner][1], "splits": modeling,
                            "test_model_coefficients": coefficients(holdout_model)})
    predictions = pd.concat(evidence, ignore_index=True)
    predictions.to_csv(METRICS / "backtest.csv", index=False)
    pd.DataFrame(comparators).to_csv(METRICS / "comparison.csv", index=False)
    pd.DataFrame(expanding).to_csv(METRICS / "expanding_backtest.csv", index=False)
    pd.DataFrame(importance).to_csv(METRICS / "importance.csv", index=False)
    joblib.dump(models, MODELS / "weekly.joblib", compress=3)
    dump(METRICS / "evaluation.json", {"seed": SEED, "results": results, "panel_rows": len(panel),
                                      "source_sha256": profile["source_sha256"], "weekly_periods": panel.Week.nunique(),
                                      "zero_course_weeks": int(panel.Demand.eq(0).sum()),
                                      "selection": "Minimum pooled validation MAE independently by horizon and target"})
    return results
