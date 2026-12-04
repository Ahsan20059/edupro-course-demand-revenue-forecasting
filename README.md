# EduPro Insights

EduPro Insights turns an online course catalog and transaction ledger into weekly demand and revenue point forecasts. The nine-page Streamlit app covers recorded activity, course and category outlooks, instructor attribution, fixed-demand pricing scenarios, model diagnostics, explanations and data quality.

## Data and results

The internship-supplied workbook includes 3,000 users, 60 instructors, 60 courses in 12 categories, and 10,000 transactions dated 1 January–30 December 2025. The joins reconcile to 911,323.47 dataset currency units. Demand measures recorded transactions, including 6,403 zero-amount rows. Courses and teachers join through separate verified transaction keys. The user key is validated locally and personal details stay in the source workbook.

| Target | Horizon | Selected model | Held-out MAE |
|---|---|---|---:|
| Transactions | +1 week | Lasso, α 0.1 | 1.397 |
| Transactions | +2 weeks | Lasso, α 0.1 | 1.389 |
| Revenue | +1 week | Random forest, depth 9 | 122.65 units |
| Revenue | +2 weeks | Historical weekly mean | 121.24 units |

Data ends on 30 December 2025. Forecast weeks start on 31 December 2025 and 7 January 2026, with platform point forecasts of 17,987.64 and 17,525.45 units. The two-week sum is 35,513.10 units. Demand performance is close to the historical mean. Calibrated intervals, annual seasonality, new-course estimates and causal pricing effects need additional evidence.

![Running aggregate dashboard](docs/screenshots/demo-overview.png)

## Architecture

Excel → schema discovery and reconciled joins → course-week panel → chronological validation → Joblib pipelines and forecast CSVs → Streamlit dashboard and ReportLab publications.

Python 3.12, Pandas, NumPy, OpenPyXL, scikit-learn, Joblib, Streamlit, Plotly, Matplotlib, ReportLab and Pytest power the project.

## Run the published dashboard

The checkout includes the aggregate snapshot, forecast outputs, and model diagnostics in `demo/`. The nine-page dashboard starts without the original workbook, GitHub secrets, or a training run.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. The aggregate dashboard includes category-level activity, forecasts, model comparisons, and a fixed-demand price scenario. Course-level records, instructor attribution, and individual model diagnostics are available in the private workflow.

## Reproduce locally with the authorized workbook

Place the original workbook at `data/raw/EduPro Online Platform.xlsx`. The source workbook, processed private records, and fitted Joblib estimators are ignored by Git. Training and the following commands recreate the private analysis. Restart Streamlit after generating these artifacts to load the private analytical mode.

```bash
python scripts/run_training.py
python scripts/generate_forecasts.py
python scripts/generate_reports.py
python -m pytest -q
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Select this repository, the `main` branch, and `app.py`. Choose Python 3.12 in Advanced settings. The app loads its precomputed aggregate data and forecast artifacts from `demo/`, and requires no secrets. For a refreshed standalone snapshot from an authorized local analysis, run `python scripts/export_demo.py deployment-build` with a new destination and review its allowlisted aggregate files before publication.

Community Cloud reads the root `requirements.txt`. Joblib 1.5.1 and scikit-learn 1.6.1 are pinned for the locally fitted estimators. The aggregate app reads the published forecast and diagnostics and does not deserialize models at startup. Existing deployments that point to a script under `pages/` use the same grouped navigation and theme.

[Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Submission guide](SUBMISSION_GUIDE.md)

## Documentation

- [Research report](docs/research_report.md) · [Research paper PDF](docs/research_paper.pdf)
- [Executive summary](docs/executive_summary.md) · [Executive summary PDF](docs/executive_summary.pdf)
- [Methodology and leakage audit](docs/methodology.md) · [Technical documentation](docs/technical_documentation.md)
- [Data dictionary](docs/data_dictionary.md) · [Limitations](docs/limitations.md)
