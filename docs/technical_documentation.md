# Technical documentation

## Pipeline

- `src/data.py` reads each worksheet, discovers schema roles, profiles dtypes and completeness, checks keys, and reconciles many-to-one joins. Exact duplicate rows are dropped from analytical copies. Conflicting transaction keys, invalid dates or amounts, and unmatched course keys fail ingestion. Invalid instructor joins disable attribution without removing activity.
- `src/forecasting.py` builds the eligible panel, transforms histories, aligns each direct horizon, applies demand nonnegativity, aggregates predictions and computes the fixed-volume price scenario.
- `src/train.py` fits five regression families and benchmarks. Numerical median imputation and scaling, categorical imputation, unknown-safe one-hot encoding and constant-feature removal live in the estimator pipeline.
- `src/reporting.py` computes EDA, renders charts and generates Markdown and PDF editions from the same results.
- `app.py` registers nine Streamlit pages. The page scripts use shared dashboard functions in `src/dashboard.py`, frontend styles in `assets/`, and cached data and model loading.

## Artifacts

`data/processed/quality.json` records workbook schemas, checks and the original checksum. Processed files contain local catalog and coded instructor/activity data. `artifacts/metrics/` contains candidate validation results, selected/baseline held-out predictions for each origin, an expanding-window assessment, permutation importance, training feature correlations and EDA. `artifacts/models/weekly.joblib` stores the four selected production estimators and `artifacts/forecasts/` provides course, category and platform projections. The saved source fingerprint prevents mixing processed, model-evaluation and forecast outputs across data sources. Regenerate in order after changing the source workbook or forecasting logic.

MAE is mean absolute error. RMSE emphasizes large misses. R² compares squared error with the squared error of a test-set mean, and can be negative. WAPE divides summed absolute error by summed absolute realized values. Bias is mean prediction minus observation. R² and WAPE are undefined for constant targets and zero denominators respectively.

## Scenario and deployment

At fixed demand, scenario revenue = direct forecast revenue + forecast demand × (new unit price − reference unit price). The course version uses the listed catalog price and the category demo uses rounded historical revenue per transaction. The scenario preserves the baseline at an unchanged price. A zero baseline leaves relative change undefined. Absolute scenario revenue can be signed because it is a change applied to a modeled starting point. Reference price, demand and direct model output are different inputs to this calculation.

The aggregate export contains category-week history and forecasts plus pooled model scores. Individual diagnostics, course selectors and instructor attribution require the local artifacts. Run the published build with `streamlit run app.py`; `demo/manifest.json` activates its data reader. The minimal deployment requirements omit training and PDF dependencies.

## Verification and troubleshooting

Run `python -m pytest -q` inside the project after training and generating forecasts. Recreate the pinned Python 3.12 environment if dependency imports or Joblib deserialization fail. Check `data/processed/quality.json` for changed schemas. A dashboard artifact error means the build is incomplete or mismatched, so rerun training and forecast scripts and restart Streamlit. If the default port is busy, add `--server.port 8502`. See the [methodology](methodology.md) for provenance, splits and forecast assumptions.
