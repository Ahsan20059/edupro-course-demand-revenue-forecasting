"""Data access and reusable Streamlit UI."""
from base64 import b64encode
from dataclasses import dataclass
from html import escape
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import FORECASTS, METRICS, MODELS, PROCESSED, ROOT
from src.forecasting import FEATURES, LABELS, TARGETS, accounting_scenario, make_panel, origin_features, predict

PURPLE = "#7257D9"
DEEP = "#5941B8"
PALETTE = [DEEP, "#7257D9", "#8370D9", "#A78BFA", "#B6A4E8", "#C7B9F1", "#D4C8F7", "#E2DAF9", "#9684CE", "#AB9BDD", "#C2B4EE", "#EEE8FC"]
CATEGORY = "CourseCategory"
METRIC_LABELS = {"Demand": "Transactions", "Revenue": "Recorded revenue"}
DISPLAY = {"CourseID": "Course ID", "CourseName": "Course", CATEGORY: "Category", "CourseLevel": "Level",
           "CourseType": "Type", "CoursePrice": "Listed price", "CourseDuration": "Duration", "CourseRating": "Rating"}
DEMO = ROOT / "demo"
LOCAL_ARTIFACTS = (PROCESSED / "quality.json", FORECASTS / "manifest.json", MODELS / "weekly.joblib")
PUBLIC = (DEMO / "manifest.json").is_file() and not all(path.is_file() for path in LOCAL_ARTIFACTS)


@dataclass
class Context:
    history: pd.DataFrame
    forecast: pd.DataFrame
    comparison: pd.DataFrame
    backtest: pd.DataFrame
    importance: pd.DataFrame
    evaluation: dict
    quality: dict
    courses: pd.DataFrame
    activity: pd.DataFrame
    teachers: pd.DataFrame


def json_file(path):
    return json.loads(path.read_text())


@st.cache_data
def read_context():
    if PUBLIC:
        source = DEMO
        manifest = json_file(source / "manifest.json")
        return Context(pd.read_csv(source / "weekly.csv", parse_dates=["Week"]),
                       pd.read_csv(source / "forecast.csv", parse_dates=["Week"]),
                       pd.read_csv(source / "comparison.csv"), pd.read_csv(source / "backtest.csv", parse_dates=["Week"]),
                       pd.read_csv(source / "importance.csv"), {"results": manifest["results"]},
                       manifest["quality"], pd.read_csv(source / "catalog.csv"), pd.DataFrame(), pd.DataFrame())
    courses = pd.read_csv(PROCESSED / "courses.csv", dtype={"CourseID": str})
    activity = pd.read_csv(PROCESSED / "activity.csv", parse_dates=["TransactionDate", "Week"],
                           dtype={"CourseID": str, "TeacherID": str})
    teachers_path = PROCESSED / "teachers.csv"
    teacher = pd.read_csv(teachers_path, dtype={"TeacherID": str}) if teachers_path.exists() else pd.DataFrame()
    history = make_panel(activity, courses)
    quality = json_file(PROCESSED / "quality.json")
    evaluation = json_file(METRICS / "evaluation.json")
    if len({quality["source_sha256"], evaluation["source_sha256"],
            json_file(FORECASTS / "manifest.json")["source_sha256"]}) != 1:
        raise ValueError("Processed data and the evaluation stem from different workbooks. Rerun training and forecasts.")
    return Context(history, pd.read_csv(FORECASTS / "course.csv", parse_dates=["Week"], dtype={"CourseID": str}),
                   pd.read_csv(METRICS / "comparison.csv"), pd.read_csv(METRICS / "backtest.csv", parse_dates=["Week"], dtype={"CourseID": str}),
                   pd.read_csv(METRICS / "importance.csv"), evaluation, quality, courses, activity, teacher)


def context():
    try:
        return read_context()
    except (OSError, ValueError) as error:
        st.error(f"Dashboard artifacts are unavailable. Run the training and forecast commands in the README. {error}")
        st.stop()


@st.cache_resource
def load_models():
    import joblib

    return joblib.load(MODELS / "weekly.joblib")


def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def number(value, digits=0):
    return f"{value:,.{digits}f}"


ICONS = {
    "payments": 'M3 6h18v12H3z M7 12h.01 M17 12h.01 M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
    "shopping_bag": 'M5 8h14l1 13H4z M9 10V6a3 3 0 0 1 6 0v4',
    "show_chart": 'M3 18l6-6 4 4 7-9 M16 7h4v4',
    "menu_book": 'M12 7c-3-3-7-3-9-2v14c4-2 7-1 9 1m0-13c3-3 7-3 9-2v14c-4-2-7-1-9 1V7',
    "compare_arrows": 'M3 9h17l-4-4 M21 15H4l4 4',
    "groups": 'M9 13a3 3 0 1 0 0-6 3 3 0 0 0 0 6Zm6-6a3 3 0 0 1 0 6M3 20v-2c0-4 12-4 12 0v2m2-5c3 .3 4 1.3 4 3v2',
    "work": 'M3 7h18v13H3z M8 7V4h8v3 M3 12h18m-9 0v3',
    "star": 'M12 3l3 6 7 1-5 5 1 7-6-3-6 3 1-7-5-5 7-1z',
    "tune": 'M4 7h6m4 0h6M4 17h10m4 0h2M10 4v6m4 4v6',
}


def kpi(label, value, note, icon):
    graphic = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#5941B8" '
        f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="{ICONS[icon]}"/></svg>'
    )
    artwork = b64encode(graphic.encode()).decode()
    st.html(
        '<div class="metric"><div class="metric-label">'
        f'<img src="data:image/svg+xml;base64,{artwork}" width="17" height="17" alt="">'
        f'{escape(label)}</div>'
        f'<div class="metric-value">{escape(value)}</div><div class="metric-note">{escape(note)}</div></div>'
    )


def theme(fig, height=340, legend=True):
    fig.update_layout(
        height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", autosize=True,
        margin=dict(l=8, r=16, t=12, b=10), showlegend=legend,
        font=dict(family="Inter, Arial, sans-serif", color="#555b72", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="white", font_color="#20243A"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, title_standoff=10)
    fig.update_yaxes(gridcolor="#E8EAF2", zeroline=False, automargin=True, title_standoff=10)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "displayModeBar": False})


def series_chart(history, forecast, target):
    history = history.groupby("Week", as_index=False)[target].sum()
    forecast = forecast.groupby("Week", as_index=False)[target].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.Week, y=history[target], name="Recorded history",
                             mode="lines", line=dict(color=PURPLE, width=2.6),
                             fill="tozeroy", fillcolor="rgba(167,139,250,.13)",
                             hovertemplate="%{x|%d %b %Y}<br>%{y:,.2f}<extra>Recorded history</extra>"))
    if not forecast.empty:
        cutoff = forecast.Week.min()
        anchor = history.loc[history.Week.eq(cutoff - pd.Timedelta(days=7))]
        projected = pd.concat([anchor, forecast], ignore_index=True)
        fig.add_trace(go.Scatter(x=projected.Week, y=projected[target], name="Point forecast",
                                 mode="lines+markers", line=dict(color=DEEP, width=2.5, dash="dash"),
                                 marker=dict(size=[0] * len(anchor) + [7] * len(forecast)),
                                 hovertemplate="%{x|%d %b %Y}<br>%{y:,.2f}<extra>Forecast path</extra>"))
        fig.add_vline(x=cutoff, line_width=1, line_dash="dot", line_color="#969BAD")
    fig.update_yaxes(title_text="Dataset currency units" if target == "Revenue" else "Transactions")
    fig.update_xaxes(tickformat="%b %y", hoverformat="%d %b %Y", nticks=10)
    theme(fig, 345)


def horizontal(data, x, y, height=310):
    fig = px.bar(data.sort_values(x), x=x, y=y, orientation="h", color_discrete_sequence=[PURPLE])
    fig.update_yaxes(title_text=None, showgrid=False)
    fig.update_xaxes(gridcolor="#E8EAF2", showgrid=True)
    theme(fig, height, legend=False)


def table(frame, height=None):
    shown = frame.rename(columns=DISPLAY).copy()
    if "Week" in shown and pd.api.types.is_datetime64_any_dtype(shown.Week):
        shown["Week"] = shown.Week.dt.date
    options = {}
    for name in shown.select_dtypes(include="floating"):
        options[name] = st.column_config.NumberColumn(name, format="%.2f")
    st.dataframe(shown, hide_index=True, use_container_width=True, height=height, column_config=options)


def download(frame, name, label="Download CSV"):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv")


def scoped(d, *, dates=True, horizon=True, levels=False):
    filters = st.columns(2 + int(horizon) + int(levels) - int(not dates))
    idx = 0
    with filters[idx]:
        category = st.selectbox("Category", ["All categories", *sorted(d.history[CATEGORY].unique())])
    idx += 1
    level = "All levels"
    if levels and not PUBLIC:
        with filters[idx]:
            level = st.selectbox("Level", ["All levels", *sorted(d.courses.CourseLevel.dropna().unique())])
        idx += 1
    history = d.history
    forecast = d.forecast
    if category != "All categories":
        history = history.loc[history[CATEGORY].eq(category)]
        forecast = forecast.loc[forecast[CATEGORY].eq(category)]
    if level != "All levels":
        history = history.loc[history.CourseLevel.eq(level)]
        forecast = forecast.loc[forecast.CourseID.isin(history.CourseID.unique())]
    catalog = d.courses
    if category != "All categories":
        catalog = catalog.loc[catalog[CATEGORY].eq(category)]
    if level != "All levels":
        catalog = catalog.loc[catalog.CourseLevel.eq(level)]
    if dates:
        weeks = sorted(d.history.Week.dt.date.unique())
        with filters[idx]:
            selected = st.date_input("Historical weeks starting", [weeks[0], weeks[-1]],
                                     min_value=weeks[0], max_value=weeks[-1])
        idx += 1
        if len(selected) == 2:
            history = history.loc[history.Week.between(pd.Timestamp(selected[0]), pd.Timestamp(selected[1]))]
        else:
            st.caption("Choose both dates to apply the historical filter.")
    if horizon:
        with filters[idx]:
            end = st.selectbox("Forecast horizon", [1, 2], index=1, format_func=lambda n: f"{n} {'week' if n == 1 else 'weeks'}")
        forecast = forecast.loc[forecast.Horizon.le(end)]
    return history, forecast, catalog


def forecast_note():
    first = context().forecast.Week.min()
    cutoff = (first - pd.Timedelta(days=1)).strftime("%d %b %Y")
    st.caption(f"Wednesday–Tuesday weeks. Point forecasts start after {cutoff}. Independent weekly origins are too few for calibrated intervals. Demand counts recorded transactions, including zero-amount rows.")


def catalog_label(catalog):
    return catalog.CourseName + " · " + catalog.CourseID


def rollup(history, column):
    return history.groupby(column, as_index=False)[TARGETS].sum()


def course_ranking(history, catalog):
    if PUBLIC:
        return rollup(history, CATEGORY)
    return rollup(history, "CourseID").merge(catalog[["CourseID", "CourseName", CATEGORY]], on="CourseID", validate="one_to_one")


def overview():
    d = context()
    heading("Overview", "Course Demand & Revenue Intelligence")
    history, forecast, catalog = scoped(d)
    count = catalog.Courses.sum() if PUBLIC else len(catalog)
    columns = st.columns(4)
    cards = [
        ("Historical revenue", number(history.Revenue.sum()), "Dataset currency units", "payments"),
        ("Transaction demand", number(history.Demand.sum()), "Recorded transaction rows", "shopping_bag"),
        ("Forecast revenue", number(forecast.Revenue.sum()), "Selected horizon · currency units", "show_chart"),
        ("Catalog courses", number(count), "Within the selected category", "menu_book"),
    ]
    for col, card in zip(columns, cards):
        with col:
            kpi(*card)
    left, right = st.columns([2.25, 1])
    by_category = rollup(history, CATEGORY).sort_values("Revenue", ascending=False)
    with left:
        with st.container(border=True):
            st.subheader("Historical revenue & forecast")
            series_chart(history, forecast, "Revenue")
    with right:
        with st.container(border=True):
            st.subheader("Revenue by category")
            positive = by_category.loc[by_category.Revenue.gt(0)]
            if positive.empty or by_category.Revenue.lt(0).any():
                st.info("A contribution donut requires non-negative category totals and positive revenue.")
            else:
                fig = go.Figure(go.Pie(labels=positive[CATEGORY], values=positive.Revenue, hole=.67,
                                       marker=dict(colors=PALETTE), textinfo="none",
                                       hovertemplate="%{label}<br>%{value:,.2f} units · %{percent}<extra></extra>"))
                fig.update_layout(annotations=[dict(text=number(positive.Revenue.sum()), x=.5, y=.5, showarrow=False,
                                                    font=dict(size=21, color="#20243A"))])
                theme(fig, 253, legend=False)
                st.caption("Top category")
                st.markdown(f"**{positive.iloc[0][CATEGORY]}** · {positive.iloc[0].Revenue / positive.Revenue.sum():.1%}")
    left, right = st.columns([2.25, 1])
    ranking = course_ranking(history, catalog)
    label = CATEGORY if PUBLIC else "CourseName"
    with left:
        with st.container(border=True):
            st.subheader("Demand comparison")
            bars = ranking.nlargest(8, "Demand").copy()
            if not PUBLIC:
                bars[label] = catalog_label(bars)
            horizontal(bars, "Demand", label)
    with right:
        with st.container(border=True):
            st.subheader("Forecast summary")
            table(forecast.groupby(["Week"], as_index=False)[TARGETS].sum(), height=112)
            forecast_note()
    st.subheader("Top revenue contributors")
    table(ranking.nlargest(12, "Revenue"))
    download(ranking, "historical-ranking.csv")


def course_demand():
    d = context()
    heading("Course Demand", "Observed activity and direct forecasts for weekly transaction volume.")
    history, forecast, catalog = scoped(d, levels=True)
    if not PUBLIC and not catalog.empty:
        labels = dict(zip(catalog.CourseID, catalog_label(catalog)))
        chosen = st.selectbox("Course", [None, *labels], format_func=lambda value: labels.get(value, "All filtered courses"))
        if chosen:
            history = history.loc[history.CourseID.eq(chosen)]
            forecast = forecast.loc[forecast.CourseID.eq(chosen)]
            catalog = catalog.loc[catalog.CourseID.eq(chosen)]
    a, b = st.columns(2)
    with a:
        kpi("Observed demand", number(history.Demand.sum()), "Historical filter · transactions", "shopping_bag")
    with b:
        kpi("Forecast demand", number(forecast.Demand.sum(), 1), "Expected transactions · selected weeks", "show_chart")
    with st.container(border=True):
        st.subheader("Weekly demand")
        series_chart(history, forecast, "Demand")
        forecast_note()
    a, b = st.columns(2)
    with a:
        st.subheader("Demand ranking")
        rank = course_ranking(history, catalog).nlargest(10, "Demand")
        if not PUBLIC:
            rank["Course"] = catalog_label(rank)
        horizontal(rank, "Demand", CATEGORY if PUBLIC else "Course")
    with b:
        st.subheader("Held-out demand comparison")
        result = selection(d, "Demand", 1)
        rows = selected_rows(d, result)
        if not PUBLIC:
            rows = rows.loc[rows.CourseID.isin(catalog.CourseID)]
        else:
            rows = rows.loc[rows[CATEGORY].isin(catalog[CATEGORY])]
        diagnostic = rows.groupby("Week", as_index=False)[["Actual", "Predicted"]].sum()
        if diagnostic.empty:
            st.info("No held-out rows match this selection.")
        else:
            fig = px.line(diagnostic, x="Week", y=["Actual", "Predicted"], markers=True,
                          color_discrete_sequence=[DEEP, "#159A80"])
            theme(fig, 305)
    st.subheader("Demand forecast detail")
    columns = [c for c in ["Week", "Horizon", "CourseID", CATEGORY, "Demand"] if c in forecast]
    out = forecast[columns].sort_values(["Week", "Demand"], ascending=[True, False])
    table(out, height=270)
    download(out, "demand-forecast.csv")
    st.caption("Cold-start predictions require launch and availability history. This model uses courses with recorded activity.")


def revenue():
    d = context()
    heading("Revenue Forecast", "Recorded transaction revenue and a bottom-up forecast in dataset currency units.")
    history, forecast, catalog = scoped(d)
    actual = history.Revenue.sum()
    future = forecast.Revenue.sum()
    steps = forecast.Horizon.nunique()
    previous = d.history.loc[d.history.Week.isin(sorted(d.history.Week.unique())[-steps:]) &
                             d.history[CATEGORY].isin(catalog[CATEGORY].unique())].Revenue.sum() if steps else 0
    growth = (future - previous) / previous if previous else None
    columns = st.columns(3)
    for col, card in zip(columns, [
        ("Recorded revenue", number(actual, 2), "Selected historical weeks", "payments"),
        ("Forecast revenue", number(future, 2), "Sum across the selected horizon", "show_chart"),
        ("Change vs. preceding weeks", f"{growth:+.1%}" if growth is not None else "Unavailable",
         f"Compared with the last {steps or 'selected'} recorded week(s)", "compare_arrows"),
    ]):
        with col:
            kpi(*card)
    with st.container(border=True):
        st.subheader("Historical revenue & future outlook")
        series_chart(history, forecast, "Revenue")
        forecast_note()
    group = forecast.groupby(CATEGORY, as_index=False).Revenue.sum()
    group["Contribution"] = np.where(future != 0, group.Revenue / (future or 1) * 100, np.nan)
    left, right = st.columns(2)
    with left:
        st.subheader("Revenue by category")
        horizontal(group, "Revenue", CATEGORY, 360)
    with right:
        st.subheader("Forecast contribution")
        table(group.sort_values("Revenue", ascending=False).rename(columns={"Contribution": "Contribution %"}), height=360)
    st.subheader("Weekly forecast detail")
    table(forecast, height=270)
    download(forecast, "revenue-forecast.csv")


def categories():
    d = context()
    heading("Category Analytics", "Compare catalog mix, recorded revenue and forecast contribution.")
    history, forecast, catalog = scoped(d)
    by_category = rollup(history, CATEGORY)
    mix = (catalog[[CATEGORY, "Courses", "Average listed price"]] if PUBLIC else
           catalog.groupby(CATEGORY, as_index=False).agg(Courses=("CourseID", "size"), **{"Average listed price": ("CoursePrice", "mean")}))
    combined = mix.merge(by_category, on=CATEGORY, how="left").merge(
        forecast.groupby(CATEGORY, as_index=False).Revenue.sum().rename(columns={"Revenue": "Forecast revenue"}), on=CATEGORY, how="left")
    for name in ["Demand", "Revenue", "Forecast revenue"]:
        combined[name] = combined[name].fillna(0)
    combined["Demand per course"] = combined.Demand / combined.Courses
    combined["Revenue per course"] = combined.Revenue / combined.Courses
    total = combined.Revenue.sum()
    combined["Historical revenue share %"] = combined.Revenue / total * 100 if total else np.nan
    left, right = st.columns(2)
    with left:
        st.subheader("Historical transaction demand")
        horizontal(combined, "Demand", CATEGORY, 375)
    with right:
        st.subheader("Recorded revenue contribution")
        horizontal(combined, "Revenue", CATEGORY, 375)
    table(combined.sort_values("Revenue", ascending=False))
    download(combined, "category-performance.csv")
    if not PUBLIC:
        st.subheader("Course level comparison")
        table(rollup(history, "CourseLevel"))


def instructors():
    d = context()
    heading("Instructor Analytics", "Experience, ratings and historical transaction attribution.")
    if PUBLIC:
        st.info("The aggregate demo omits instructor records and instructor-linked transaction breakdowns.")
        return
    if d.teachers.empty:
        st.info("The workbook does not contain a discoverable instructor table.")
        return
    teachers = d.teachers
    columns = st.columns(3)
    for col, card in zip(columns, [
        ("Instructors", number(len(teachers)), "Roster records", "groups"),
        ("Median experience", number(teachers.YearsOfExperience.median(), 1), "Years", "work"),
        ("Mean rating", number(teachers.TeacherRating.mean(), 2), "Source rating scale", "star"),
    ]):
        with col:
            kpi(*card)
    a, b = st.columns(2)
    for col, field, title in [(a, "YearsOfExperience", "Experience distribution"), (b, "TeacherRating", "Rating distribution")]:
        with col:
            st.subheader(title)
            theme(px.histogram(teachers, x=field, nbins=12, color_discrete_sequence=[PURPLE]), legend=False)
    st.subheader("Expertise distribution")
    expertise = teachers.groupby("Expertise", as_index=False).size().rename(columns={"size": "Instructors"})
    horizontal(expertise, "Instructors", "Expertise", 375)
    if "TeacherID" not in d.activity:
        st.info("No valid transaction-level instructor key is available for attribution.")
        return
    st.subheader("Transaction attribution by experience")
    linked = d.activity.merge(teachers, on="TeacherID", validate="many_to_one").merge(
        d.courses[["CourseID", CATEGORY]], on="CourseID", validate="many_to_one")
    linked["Experience band"] = pd.cut(linked.YearsOfExperience, [-1, 4, 9, 100], labels=["0–4 years", "5–9 years", "10+ years"])
    linked["Rating band"] = pd.cut(linked.TeacherRating, [0, 2, 3, 4, 5], include_lowest=True,
                                   labels=["0–2", ">2–3", ">3–4", ">4–5"])
    for field in ["Experience band", "Rating band"]:
        table(linked.groupby(field, observed=True, as_index=False).Amount.agg(Transactions="size", Revenue="sum"))
    alignment = linked.Expertise.str.strip().str.casefold().eq(linked[CATEGORY].str.strip().str.casefold())
    st.caption(f"Exact expertise/category label match on {alignment.mean():.1%} of transactions. Attribution uses recorded TeacherID. Courses have several observed instructors and future assignments are unavailable.")


def scenario():
    d = context()
    heading("Scenario Simulator", "Estimate the accounting effect of a price change at fixed forecast demand.")
    h = st.selectbox("Forecast horizon", [1, 2], format_func=lambda n: f"Week +{n}")
    forecasts = d.forecast.loc[d.forecast.Horizon.eq(h)]
    if PUBLIC:
        choice = st.selectbox("Category", sorted(forecasts[CATEGORY].unique()))
        base = forecasts.loc[forecasts[CATEGORY].eq(choice)].iloc[0]
        historical = d.history.loc[d.history[CATEGORY].eq(choice)]
        old = historical.Revenue.sum() / historical.Demand.sum()
    else:
        labels = dict(zip(d.courses.CourseID, catalog_label(d.courses)))
        available = forecasts.merge(d.courses[["CourseID", "CoursePrice"]], on="CourseID")
        paid = available.sort_values(["CoursePrice", "CourseID"], ascending=[False, True]).CourseID.tolist()
        choice = st.selectbox("Course", paid, format_func=lambda value: labels[value])
        base = available.loc[available.CourseID.eq(choice)].iloc[0]
        old = float(base.CoursePrice)
    new = st.number_input("Scenario unit price", min_value=0.0, value=round(old, 2), step=1.0,
                          format="%.2f", key=f"price_{choice}")
    supported_max = float(d.courses["Average listed price" if PUBLIC else "CoursePrice"].max())
    if new > supported_max:
        st.warning(f"The scenario price exceeds the highest available {'category average' if PUBLIC else 'listed price'} ({supported_max:,.2f}).")
    case = accounting_scenario(base.Demand, base.Revenue, old if not PUBLIC else round(old, 2), new)
    a, b, c = st.columns(3)
    with a:
        kpi("Baseline revenue", number(base.Revenue, 2), "Direct selected forecast · currency units", "payments")
    with b:
        kpi("Scenario revenue", number(case["Revenue"], 2), "Fixed-demand adjustment · currency units", "tune")
    with c:
        relative = case["Relative change"]
        note = f"{relative:+.1%} relative change" if relative is not None else "Relative change unavailable at zero baseline"
        kpi("Revenue change", f'{case["Revenue change"]:+,.2f}', note, "compare_arrows")
    st.caption(f"Expected transactions stay at {base.Demand:,.2f}. Reference unit price {old:,.2f}; scenario unit price {new:,.2f}.")
    for tab, title, values in zip(st.tabs(["Revenue", "Demand"]), ["Currency units", "Transactions"],
                                  [[base.Revenue, case["Revenue"]], [base.Demand, case["Demand"]]]):
        with tab:
            fig = go.Figure(go.Bar(x=["Baseline", "Scenario"], y=values, marker_color=[DEEP, "#A78BFA"]))
            fig.update_yaxes(title_text=title)
            theme(fig, 310, legend=False)
    st.info("Scenario revenue adds forecast transactions × price change to the direct revenue forecast. Price elasticity, course metadata changes and instructor changes have no validated scenario model.")


def selection(d, target, horizon):
    return next(row for row in d.evaluation["results"] if row["target"] == target and row["horizon"] == horizon)


def selected_rows(d, result):
    rows = d.backtest
    return rows.loc[rows.Horizon.eq(result["horizon"]) & rows.Target.eq(result["target"]) &
                    rows.Model.eq(result["selected"]) & rows.Period.eq("Test")].copy()


def model_performance():
    d = context()
    heading("Model Performance", "Chronological validation, untouched test targets and naive reference forecasts.")
    a, b = st.columns(2)
    with a:
        target = st.selectbox("Target", TARGETS)
    with b:
        horizon = st.selectbox("Horizon", [1, 2], format_func=lambda value: f"Week +{value}")
    result = selection(d, target, horizon)
    rows = selected_rows(d, result)
    split = result["splits"]
    st.markdown(f"**Selected model · {result['selected']}**")
    st.caption("Lowest pooled validation MAE. " + " · ".join(f"{name.title()} {value['start']} to {value['end']}" for name, value in split.items()))
    comparisons = d.comparison.loc[d.comparison.Target.eq(target) & d.comparison.Horizon.eq(horizon)]
    for pane, label in zip(st.tabs(["Validation comparison", "Held-out test"]), ["Validation", "Test"]):
        with pane:
            table(comparisons.loc[comparisons.Period.eq(label)].sort_values("MAE").drop(columns=["Horizon", "Target", "Period"]))
    st.caption("MAE is typical absolute error. RMSE gives greater weight to large errors. R² is relative to a constant mean. WAPE divides total absolute error by absolute actuals. Bias is predicted minus actual.")
    rows["Residual"] = rows.Predicted - rows.Actual
    left, right = st.columns(2)
    with left:
        st.subheader("Actual vs. predicted")
        fig = px.scatter(rows, x="Actual", y="Predicted", color_discrete_sequence=[PURPLE], opacity=.53)
        lower = min(rows.Actual.min(), rows.Predicted.min())
        upper = max(rows.Actual.max(), rows.Predicted.max())
        fig.add_trace(go.Scatter(x=[lower, upper], y=[lower, upper], mode="lines", line=dict(color="#969BAD", dash="dot")))
        theme(fig, 300, False)
    with right:
        st.subheader("Residual distribution")
        theme(px.histogram(rows, x="Residual", nbins=25, color_discrete_sequence=[PURPLE]), 300, False)
    st.subheader("Held-out error by category")
    rows["Absolute error"] = rows.Residual.abs()
    table(rows.groupby(CATEGORY, as_index=False).agg(MAE=("Absolute error", "mean"),
                                                    Bias=("Residual", "mean"), Observations=("Residual", "size")))
    st.subheader("Forecast backtesting by origin")
    signed = rows.groupby("Week", as_index=False)[["Actual", "Predicted"]].sum()
    chart = px.line(signed, x="Week", y=["Actual", "Predicted"], markers=True, color_discrete_sequence=[DEEP, "#159A80"])
    theme(chart, 300)
    download(comparisons, "model-comparison.csv")
    expanding_path = (DEMO if PUBLIC else METRICS) / "expanding_backtest.csv"
    if expanding_path.is_file():
        with st.expander("Expanding-window backtest"):
            expanding = pd.read_csv(expanding_path)
            table(expanding.loc[expanding.Target.eq(target) & expanding.Horizon.eq(horizon)].drop(columns=["Horizon", "Target", "Model"]))
            st.caption("Each diagnostic fit uses only labels available at the listed origin. Model selection and primary held-out scores use the frozen test fit.")
    if PUBLIC:
        st.caption("Diagnostic plots use category-week totals. Comparison metrics retain pooled course-week scores.")


def explanations():
    d = context()
    heading("Explainability", "How historical indicators influence the selected predictive models.")
    left, right = st.columns(2)
    with left:
        target = st.selectbox("Target", TARGETS)
    with right:
        horizon = st.selectbox("Horizon", [1, 2], format_func=lambda value: f"Week +{value}")
    result = selection(d, target, horizon)
    st.subheader(result["selected"])
    importance = d.importance.loc[d.importance.Target.eq(target) & d.importance.Horizon.eq(horizon)].copy()
    importance["Indicator"] = importance.Feature.map(LABELS)
    horizontal(importance, "MAE increase", "Indicator", 415)
    st.caption("Held-out permutation importance averages the MAE change over 12 shuffles. Correlated inputs can share importance. Scores describe model behavior.")
    coefficients = result.get("test_model_coefficients", [])
    if coefficients:
        with st.expander("Linear model coefficients"):
            table(pd.DataFrame(coefficients))
    st.caption("Listed price, duration, ratings and instructor attributes are snapshots or lack a forecast-time assignment. These fields are excluded from the forecasting models.")
    if PUBLIC:
        return
    st.subheader("Individual forecast diagnostic")
    labels = dict(zip(d.courses.CourseID, catalog_label(d.courses)))
    current = origin_features(d.history)
    current = current.loc[current.Origin.eq(current.Origin.max())]
    chosen = st.selectbox("Course", current.CourseID.tolist(), format_func=lambda value: labels[value])
    model = load_models()[horizon][target]
    original = current.loc[current.CourseID.eq(chosen)]
    prediction = predict(model, original, target)[0]
    typical = current[FEATURES].select_dtypes("number").median()
    rows = []
    for feature, value in typical.dropna().items():
        modified = original.assign(**{feature: value})
        rows.append({"Indicator": LABELS[feature], "Course input": original.iloc[0][feature],
                     "Reference median": value, "Prediction change": predict(model, modified, target)[0] - prediction})
    st.caption(f"Original estimate {prediction:,.2f}. Each diagnostic replaces one numeric feature with the latest cross-course median. Changes are independent and interactions can prevent them from summing.")
    table(pd.DataFrame(rows))


def explorer():
    d = context()
    heading("Data Explorer", "Filter the analytical records and review the workbook quality checks.")
    history, _, catalog = scoped(d, horizon=False, levels=True)
    if PUBLIC:
        st.subheader("Weekly aggregate activity")
        table(history, height=360)
        download(history, "category-activity.csv")
    else:
        a, b = st.columns(2)
        with a:
            search = st.text_input("Search by course name or ID")
        with b:
            price = st.slider("Listed price range", min_value=float(d.courses.CoursePrice.min()),
                              max_value=float(d.courses.CoursePrice.max()), value=(float(d.courses.CoursePrice.min()),
                                                                            float(d.courses.CoursePrice.max())))
        match = (catalog.CourseName.str.contains(search, case=False, regex=False)
                 | catalog.CourseID.str.contains(search, case=False, regex=False))
        filtered = catalog.loc[match & catalog.CoursePrice.between(*price)]
        summary = filtered.merge(rollup(history, "CourseID"), on="CourseID", how="left")
        summary[TARGETS] = summary[TARGETS].fillna(0)
        st.subheader("Course records and transaction summaries")
        table(summary, height=340)
        download(summary, "filtered-course-summary.csv")
    st.subheader("Data quality")
    checks = d.quality["quality"]
    names = ["duplicate_transaction_ids", "invalid_dates", "negative_amounts", "zero_price_courses", "joined_transactions"]
    table(pd.DataFrame({"Check": [name.replace("_", " ").capitalize() for name in names],
                        "Value": [checks.get(name) for name in names]}))
    with st.expander("Dataset fields"):
        if PUBLIC:
            st.markdown("**Week** · Wednesday period start. **Demand** · transaction row count. **Revenue** · sum of recorded amounts. **Category** · catalog classification.")
        else:
            table(pd.DataFrame([{"Sheet": sheet, "Field": name, "Source type": dtype}
                                for sheet, info in d.quality["sheets"].items() for name, dtype in info["fields"].items()]))
            st.caption("The explorer shows course records and transaction summaries. Names, contact details and payment methods are omitted.")
