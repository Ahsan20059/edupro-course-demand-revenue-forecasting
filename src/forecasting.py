"""Direct weekly forecasting with historical features at explicit origins."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGETS = ["Demand", "Revenue"]
HORIZONS = (1, 2)
WEEK = pd.Timedelta(days=7)
CATEGORIES = ["CourseCategory", "CourseLevel", "CourseType"]
NUMERIC = [
    "lag_demand", "lag_revenue", "demand_4w", "revenue_4w", "mean_demand",
    "mean_revenue", "realized_amount", "demand_std_4w", "demand_change", "observed_age",
]
FEATURES = NUMERIC + CATEGORIES
LABELS = {
    "lag_demand": "Latest weekly transactions", "lag_revenue": "Latest weekly revenue",
    "demand_4w": "4-week mean demand", "revenue_4w": "4-week mean revenue",
    "mean_demand": "Historical weekly demand", "mean_revenue": "Historical weekly revenue",
    "realized_amount": "Historical amount per transaction", "demand_std_4w": "4-week demand variability",
    "demand_change": "Latest weekly demand change", "observed_age": "Weeks since first activity",
    "CourseCategory": "Course category", "CourseLevel": "Course level", "CourseType": "Course type",
}


def make_panel(transactions, courses, end=None):
    """Treat courses as available after first observed transaction through cutoff."""
    transactions = transactions.copy()
    if "Week" not in transactions:
        transactions["Week"] = transactions.TransactionDate.dt.to_period("W-TUE").dt.start_time
    if end is not None:
        transactions = transactions.loc[transactions.Week <= end]
    weekly = transactions.groupby(["CourseID", "Week"]).Amount.agg(Demand="size", Revenue="sum")
    cutoff = weekly.index.get_level_values("Week").max() if end is None else end
    frames = []
    for course, activity in weekly.groupby(level="CourseID"):
        history = activity.droplevel("CourseID")
        weeks = pd.date_range(history.index.min(), cutoff, freq="7D", name="Week")
        frames.append(history.reindex(weeks, fill_value=0).assign(CourseID=course).reset_index())
    if not frames:
        raise ValueError("No eligible historical course activity.")
    return pd.concat(frames, ignore_index=True).merge(
        courses[["CourseID", *CATEGORIES]], on="CourseID", validate="many_to_one"
    ).sort_values(["CourseID", "Week"]).reset_index(drop=True)


def origin_features(panel):
    """Compute indicators at the end of the row's observed week."""
    panel = panel.sort_values(["CourseID", "Week"]).reset_index(drop=True)
    grouped = panel.groupby("CourseID", sort=False)
    features = panel[["CourseID", "Week", *CATEGORIES]].rename(columns={"Week": "Origin"}).copy()
    features["lag_demand"] = panel.Demand
    features["lag_revenue"] = panel.Revenue
    for target in TARGETS:
        variable = target.lower()
        series = grouped[target]
        features[f"mean_{variable}"] = series.expanding().mean().reset_index(level=0, drop=True)
        features[f"{variable}_4w"] = series.rolling(4, min_periods=1).mean().reset_index(level=0, drop=True)
    features["realized_amount"] = grouped.Revenue.cumsum().div(grouped.Demand.cumsum().replace(0, np.nan))
    features["demand_std_4w"] = grouped.Demand.rolling(4, min_periods=1).std(ddof=0).reset_index(level=0, drop=True)
    lag = grouped.Demand.shift()
    features["demand_change"] = panel.Demand.sub(lag).div(lag.replace(0, np.nan))
    features["observed_age"] = grouped.cumcount() + 1
    return features


def samples(panel, horizon):
    features = origin_features(panel)
    features["Week"] = features.Origin + horizon * WEEK
    return features.merge(panel[["CourseID", "Week", *TARGETS]], on=["CourseID", "Week"], validate="one_to_one")


def partitions(panel):
    weeks = sorted(panel.Week.unique())
    if len(weeks) < 36:
        raise ValueError("At least 36 observed weekly periods are required for this two-horizon design.")
    return weeks[:-22], weeks[-22:-10], weeks[-10:]


def split_samples(frame, periods, horizon):
    train, validation, test = periods
    embargo = horizon - 1
    return tuple(frame.loc[frame.Week.isin(weeks)] for weeks in (train, validation[embargo:], test[embargo:]))


@dataclass
class Baseline:
    name: str
    target: str

    def predict(self, frame):
        prefix = "lag" if self.name == "Previous week" else "mean"
        return frame[f"{prefix}_{self.target.lower()}"].to_numpy()


def model_inputs(frame):
    categoricals = frame[CATEGORIES].astype(object)
    categoricals = categoricals.where(categoricals.notna(), np.nan)
    return pd.concat([frame[NUMERIC], categoricals], axis=1)


def predict(model, frame, target):
    result = model.predict(model_inputs(frame))
    return np.maximum(0, result) if target == "Demand" else result


def generate(panel, models):
    cutoff = panel.Week.max()
    inputs = origin_features(panel)
    inputs = inputs.loc[inputs.Origin.eq(cutoff)].copy()
    frames = []
    for horizon in HORIZONS:
        frame = inputs[["CourseID", "CourseCategory"]].assign(Week=cutoff + horizon * WEEK, Horizon=horizon)
        for target in TARGETS:
            frame[target] = predict(models[horizon][target], inputs, target)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def aggregate(forecast, group):
    return forecast.groupby(["Week", "Horizon", *group], as_index=False)[TARGETS].sum()


def accounting_scenario(demand, baseline_revenue, old_price, new_price):
    """Constant-volume bridge from the direct revenue forecast."""
    values = (demand, baseline_revenue, old_price, new_price)
    if not np.isfinite(values).all() or min(demand, old_price, new_price) < 0:
        raise ValueError("Demand and both prices must be finite and non-negative.")
    revenue = baseline_revenue + demand * (new_price - old_price)
    return {
        "Demand": demand, "Revenue": revenue, "Revenue change": revenue - baseline_revenue,
        "Relative change": (revenue - baseline_revenue) / baseline_revenue if baseline_revenue else None,
    }
