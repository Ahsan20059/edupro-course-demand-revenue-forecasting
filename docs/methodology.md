# Methodology and leakage audit

## Target and availability

Each course-week has one target for recorded transaction demand (row count) and one for recorded revenue (signed amount sum). The course catalog had 60 courses with observed history. A week starts Wednesday and ends Tuesday. The 52 source weeks align with both workbook endpoints. The panel starts each course at its first observed week, carries it through the cutoff and fills gaps with zero. Each course was observed in 46–52 of those weeks. Continuous availability after first activity is an assumption because launch and retirement dates are absent. Week 52 ends 30 December 2025.

## Origin features

Let t be the most recently completed week. Origin data is joined to the target at t + h using the course key and exact period start. Latest demand and revenue are the values at t. Four-week means and demand standard deviation (population SD) use t and the previous three course-weeks. Expanding averages divide cumulative demand/revenue by observed course-weeks through t. Realized amount divides cumulative revenue by cumulative transactions through t, with missing output when the denominator is zero. Change is (demand at t − demand at t−1) ÷ demand at t−1, with missing output if the earlier value is zero or unavailable. Observed age counts course-weeks since first activity. Course category, type and level are assumed stable. EDA and scenario views retain listed prices, ratings and durations as descriptive fields.

## Chronological protocol

Source weeks 1–30 form the initial training block, 31–42 validation, and 43–52 test. Each horizon starts once lagged labels exist. The first target in each evaluation block is embargoed for horizon +2, leaving 11 validation and nine test origins at that horizon. For horizon +1, 12 validation and ten test origins are available. `evaluation.json` records the precise target start, end and row counts. During validation a single fit is scored repeatedly as observed features advance, then the winner is refit on all pretest labels and scored on test without tuning. A complementary expanding-window experiment refits the fixed winning configuration at each test origin with every target week completed by that origin. It is reported separately from the primary frozen-fit results. Final models are refit using all historical labels.

Two independent direct models per target generate week +1 and week +2 simultaneously from the last observed origin. Revenue is summed bottom-up by category and platform. Distinct course-level and aggregate accuracy can differ. Demand is floored at zero. Revenue remains signed. The source contains no negative recorded amounts. The point forecasts do not imply calibrated intervals.

## Feature and process audit

| Risk | Control |
|---|---|
| Same-period targets | Exact origin/target week join and future-target mutation tests |
| Rolling statistics using future activity | Feature transformations end at the completed origin, grouped by course |
| Missing historically dated catalog or instructor snapshots | Listed price, rating, duration and teacher attributes excluded from predictors |
| Snapshot catalog classifications | Category, type and level enter under a disclosed stability assumption |
| Future course availability | Courses enter after first activity, with no pre-entry zero rows |
| Test tuning | Candidate ranking uses validation MAE. Test scores and explanations are diagnostic |
| Fit-time leakage | Scalers, imputers, encoders and variance filtering fit within their own training partitions |
| Temporal overlap at +2 | First validation and test target weeks embargoed |
| Recursive leakage | Direct inference uses one origin and two models per target |
| IDs as features | Course key retained for grouping and joins only |
| Annual patterns | One aligned annual cycle precludes a year-over-year seasonal model |
| Collinearity | Training-only correlations retained for inspection. Related features supply different windows, and regularization handles redundancy where beneficial |

The linear coefficients are standardized/transformed model coefficients. Held-out permutation importance measures changes in MAE when one column is shuffled independently. Local median substitutions are sensitivity checks and can create combinations outside the observed data distribution. Instructor expertise alignment uses trimmed, case-insensitive exact equality against the course category label.
