# Predictive Modeling for Course Demand and Revenue Forecasting on EduPro

*[Author name]  |  Internship capstone  |  Research manuscript*

## Abstract

This study forecasts weekly transaction demand and recorded revenue using 10,000 transactions across 60 courses in 2025. Five regression families compete with historical benchmarks under chronological validation. Lasso selected for both demand horizons achieves little improvement over the historical mean. The one-week random forest improves revenue MAE slightly, and the historical mean is selected at two weeks. Bottom-up forecasts reconcile across catalog levels. The short record and undocumented availability limit planning claims.

## Keywords

transaction demand, recorded revenue, rolling forecast origin, hierarchical aggregation, leakage prevention

## 1. Introduction and objectives

EduPro needs short-range indicators for catalog and revenue planning. This study estimates the next one and two course-weeks, compares their forecast errors with simple historical rules, and aggregates course revenue through the 12 categories. Unified Mentor and Toronto Parks, Forestry & Recreation appear in the assignment context. The source does not establish ownership, affiliation or an official government dataset.

## 2. Background and problem statement

Time-aware benchmarks and chronological forecast origins matter because repeated observations from one course are related. Simple mean and last-observation forecasts provide context for any improvement. The targets are recorded activity, with demand defined as transaction count and revenue as the signed sum of transaction amounts.

![Figure 1. System architecture from workbook to delivery.](../artifacts/figures/architecture.png)

*Figure 1. System architecture from workbook to delivery.*

## 3. Source records and reconciliation

Users (3,000 × 5), Teachers (60 × 7), Courses (60 × 8) and Transactions (10,000 × 7) were identified by schema. Unique lookup keys supported many-to-one joins for course and teacher attribution. The student key was validated without joining the Users table. Revenue reconciled at 911,323.47 units across 10,000 rows.

## 4. Data preparation and exploratory analysis

From 1 January through 30 December 2025, the workbook records 6,403 zero-amount transactions, 38 zero-price courses and no recorded negative amounts. No required course or transaction key is missing or unmatched. The workbook has no currency code, transaction-status, refund or enrollment record. All recorded amounts equal their course's listed snapshot price.

Artificial Intelligence generated 202,750.67 units and the top three categories accounted for 60.7% of revenue. Data Science led observed demand with 916 transactions. Instructors range across 12 recorded expertise labels, with median experience of 6 years.

![Figure 2. Revenue and transaction volume by catalog category.](../artifacts/figures/category_mix.png)

*Figure 2. Revenue and transaction volume by catalog category.*

![Figure 3. Catalog, instructor and historical activity distributions.](../artifacts/figures/distributions.png)

*Figure 3. Catalog, instructor and historical activity distributions.*

Across courses, Spearman correlations with transaction demand were -0.16 for price, -0.07 for duration and +0.28 for rating. Price and recorded revenue correlate at +0.999. These are descriptive associations.

## 5. Feature engineering and leakage audit

The 52 Wednesday-to-Tuesday weeks form a 3,118-row panel. Courses enter at first observed activity and are carried forward to the cutoff, with 122 zero-activity course-weeks. The assumption is supported by active courses appearing in at least 46 weeks. Delistings, launches and cancellations are unavailable.

At an origin, numeric features summarize the just-completed week, four-week averages and variability, expanding averages, realized amount per transaction, weekly demand change and weeks since first observed activity. Categories, levels and types are treated as stable catalog attributes. Prices, durations, ratings and instructor attributes lack historical snapshots and are excluded. The transaction-level instructor key supplies attribution only.

## 6. Experimental setup and model development

Two direct horizons map an origin to a target week at +1 or +2. Candidate fits use the first 30 source weeks, followed by validation and then a ten-week test block. One target week is embargoed at each boundary for the two-week experiment so each evaluated origin follows the training cutoff. Pooled validation MAE selects each target/horizon winner. A refit on pretest labels is frozen through the held-out evaluation, while features advance with observed origins. A separate expanding-window diagnostic refits the selected configuration at each test origin using only labels available then.

Linear regression, Ridge, Lasso, random forests and gradient boosting are compared with naive previous-week and historical-mean benchmarks. Numerical imputation and scaling, categorical imputation and one-hot encoding, and constant-feature removal fit only within each training split. Training-only correlations identify redundancy for interpretation.

![Figure 4. Descriptive course-level Spearman correlations.](../artifacts/figures/rank_correlations.png)

*Figure 4. Descriptive course-level Spearman correlations.*

## 7. Validation comparison and held-out results

Validation MAE is pooled at course-week level. Lower values indicate better point accuracy in the target's own units.

| Candidate | Demand +1 | Demand +2 | Revenue +1 | Revenue +2 |
| --- | --- | --- | --- | --- |
| Lasso α=0.1 | 1.515 | 1.520 | 155.015 | 164.650 |
| Random forest depth 5 | 1.519 | 1.539 | 144.279 | 150.043 |
| Random forest depth 9 | 1.522 | 1.537 | 143.167 | 149.205 |
| Gradient boosting depth 3 | 1.524 | 1.552 | 145.878 | 155.431 |
| Historical weekly mean | 1.525 | 1.530 | 146.416 | 148.341 |
| Lasso α=0.01 | 1.525 | 1.531 | 155.387 | 165.271 |
| Gradient boosting depth 2 | 1.529 | 1.539 | 145.381 | 153.842 |
| Ridge α=100 | 1.532 | 1.538 | 156.544 | 161.346 |
| Ridge α=10 | 1.534 | 1.541 | 154.607 | 162.992 |
| Linear regression | 1.535 | 1.542 | 155.435 | 165.341 |
| Previous week | 2.108 | 2.156 | 189.671 | 206.588 |

## Selected models on the held-out test

| Target | Step | Selected model | MAE | RMSE | R² | WAPE | Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Demand | 1 | Lasso α=0.1 | 1.397 | 1.777 | -0.0000 | 43.6% | -0.01 |
| Revenue | 1 | Random forest depth 9 | 122.651 | 297.236 | 0.7312 | 41.4% | -10.44 |
| Demand | 2 | Lasso α=0.1 | 1.389 | 1.781 | -0.0006 | 42.9% | -0.04 |
| Revenue | 2 | Historical weekly mean | 121.244 | 295.312 | 0.7346 | 40.5% | -7.24 |

## 8. Diagnostics and feature importance

Demand R² is near or below zero, with errors close to the historical mean. The one-week forest reduced MAE only slightly versus the historical mean (122.65 versus 123.13 units), while its RMSE was marginally higher. The historical mean itself won at two weeks. Pooled revenue R² reflects cross-course differences, including zero-price courses, and provides limited evidence about timing changes.

![Figure 5. One-week forecast errors on the held-out course-week rows.](../artifacts/figures/held_out_diagnostics.png)

*Figure 5. One-week forecast errors on the held-out course-week rows.*

![Figure 6. Held-out MAE change after 12 shuffles per feature.](../artifacts/figures/permutation_importance.png)

*Figure 6. Held-out MAE change after 12 shuffles per feature.*

Permutation tests show model reliance under perturbation. Correlated inputs can share importance and permutations can break realistic feature combinations. The dashboard also provides numeric sensitivity diagnostics for individual estimates.

## 9. Forecast and business implications

| Week starts | Week ends | Expected transactions | Revenue (units) |
| --- | --- | --- | --- |
| 2025-12-31 | 2026-01-06 | 192.0 | 17,987.64 |
| 2026-01-07 | 2026-01-13 | 191.9 | 17,525.45 |

![Figure 7. Recorded weekly revenue and point forecasts after the workbook cutoff.](../artifacts/figures/revenue_forecast.png)

*Figure 7. Recorded weekly revenue and point forecasts after the workbook cutoff.*

Track revenue exposure in the top three categories and review course-level errors before setting targets. Use demand estimates as a short-term activity reference alongside the historical mean. Use the simulator to inspect the mechanical effect of a price change at fixed demand. Pricing impact requires observed price variation or a controlled study. Add availability, enrollment IDs, complete payment status and more historical periods before extending the forecast horizon.

## 10. Limitations and responsible use

The single historical cycle and small number of independent origins preclude calibrated prediction intervals or claims about annual seasonality. Historical transaction attribution does not establish instructor effects or future assignments. Personal data stays in the local workbook and is excluded from the aggregate demo. Published access requires approval for the derived business aggregates.

## 11. Conclusion

The project supplies short-horizon point estimates and reconciled category totals. Simple benchmarks remain competitive. The results support monitoring and scenario discussion with clear limits on precision and interpretation.

## References

Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.). OTexts. https://otexts.com/fpp3/

Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html

EduPro Online Platform workbook. Internship-supplied project data, transaction period 2025. Local source.
