"""Streamlit entry point shared by the dashboard and legacy page scripts."""
import streamlit as st

from src import dashboard
from src.data import ROOT


def run():
    st.set_page_config(
        page_title="EduPro Insights",
        page_icon=str(ROOT / "assets/logo.svg"),
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(ROOT / "assets/styles.css")
    st.logo(
        str(ROOT / "assets/wordmark.svg"),
        icon_image=str(ROOT / "assets/logo.svg"),
        size="large",
    )
    nav = st.navigation({
        "Overview": [
            st.Page(dashboard.overview, title="Dashboard", icon=":material/dashboard:", default=True),
        ],
        "Analytics": [
            st.Page(dashboard.course_demand, title="Course Demand", icon=":material/bar_chart:"),
            st.Page(dashboard.revenue, title="Revenue Forecast", icon=":material/show_chart:",
                    url_path="revenue_forecast"),
            st.Page(dashboard.categories, title="Category Analytics", icon=":material/category:",
                    url_path="category_analytics"),
            st.Page(dashboard.instructors, title="Instructor Analytics", icon=":material/groups:",
                    url_path="instructor_analytics"),
        ],
        "Predictive Intelligence": [
            st.Page(dashboard.scenario, title="Scenario Simulator", icon=":material/tune:",
                    url_path="scenario_simulator"),
            st.Page(dashboard.model_performance, title="Model Performance", icon=":material/analytics:"),
            st.Page(dashboard.explanations, title="Explainability", icon=":material/insights:",
                    url_path="explainability"),
        ],
        "Resources": [
            st.Page(dashboard.explorer, title="Data Explorer", icon=":material/table_view:",
                    url_path="data_explorer"),
        ],
    }, expanded=True)
    with st.sidebar:
        st.caption("v1.0 · " + ("Aggregate demo" if dashboard.PUBLIC else "Local workspace"))
    nav.run()


if __name__ == "__main__":
    run()
