from pathlib import Path

import streamlit as st

from src.dashboard import PUBLIC

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="EduPro Insights", page_icon=str(ROOT / "assets/logo.svg"),
                   layout="wide", initial_sidebar_state="auto")
st.html(ROOT / "assets/styles.css")
st.logo(str(ROOT / "assets/wordmark.svg"), icon_image=str(ROOT / "assets/logo.svg"), size="large")
nav = st.navigation({
    "Overview": [st.Page("pages/overview.py", title="Dashboard", icon=":material/dashboard:", default=True)],
    "Analytics": [
        st.Page("pages/course_demand.py", title="Course Demand", icon=":material/bar_chart:"),
        st.Page("pages/revenue_forecast.py", title="Revenue Forecast", icon=":material/show_chart:"),
        st.Page("pages/category_analytics.py", title="Category Analytics", icon=":material/category:"),
        st.Page("pages/instructor_analytics.py", title="Instructor Analytics", icon=":material/groups:"),
    ],
    "Predictive Intelligence": [
        st.Page("pages/scenario_simulator.py", title="Scenario Simulator", icon=":material/tune:"),
        st.Page("pages/model_performance.py", title="Model Performance", icon=":material/analytics:"),
        st.Page("pages/explainability.py", title="Explainability", icon=":material/insights:"),
    ],
    "Resources": [st.Page("pages/data_explorer.py", title="Data Explorer", icon=":material/table_view:")],
}, expanded=True)
with st.sidebar:
    st.caption("v1.0 · " + ("Aggregate demo" if PUBLIC else "Local workspace"))
nav.run()
