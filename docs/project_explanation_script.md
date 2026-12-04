# Project explanation video

Target running time is four to six minutes. Record the named views and read the narration at a comfortable pace. Show the local build only in a context cleared for course-level details.

## 0:00–0:40 · Overview

“EduPro Insights is my internship capstone for an online course platform. The business problem is deciding which courses to monitor and what to expect from short-term activity and revenue. The dashboard uses the supplied workbook to connect historical activity with weekly forecasts that can be compared fairly against simple baselines. Here on the overview you can see filters for time and category, four headline measures and a chart that shows where recorded history gives way to the point forecast.”

## 0:40–1:25 · Data Explorer and Category Analytics

“The workbook contains Users, Teachers, Courses and Transactions. The ledger has ten thousand transactions, and the catalog has sixty courses across twelve categories. Each transaction points to a course and an instructor through separate checked relationships. Recorded revenue reconciled to 911,323.47 dataset currency units after merging. The workbook includes no currency code and no separate enrollment records. I use recorded transactions as the demand measure, including the zero-amount rows. Category analytics shows why demand and revenue should be read together. Data Science recorded the most transactions, while Artificial Intelligence recorded the most revenue.”

## 1:25–2:20 · Model Performance

“I grouped transactions into Wednesday-to-Tuesday weeks and created one row per course after its first observed activity. The model uses information available at the end of each forecast origin, including recent transaction counts and revenue, four-week averages, historical realized unit amounts, and the recorded course category, type and level under a stability assumption. The workbook has no historical rating or instructor assignment snapshots, so these attributes are excluded from the models. I compared five regression families along with the previous-week and historical-mean baselines. Earlier weeks trained the candidates, the next block selected the winner, and the last block measured held-out performance.”

## 2:20–3:05 · Revenue Forecast and Course Demand

“The forecast models target one and two weeks beyond the end of the supplied workbook. Revenue uses a random forest for the first week and a historical weekly mean for the second week. Their platform estimates are approximately 17,988 and 17,525 currency units. Every category forecast is a sum of course forecasts, so the totals reconcile. Demand uses Lasso for both horizons and is close to the historical average. In held-out testing the one-week demand prediction missed by about 1.4 transactions per course on average. The one-week revenue forecast missed by about 123 currency units per course. Those errors matter when interpreting a particular course estimate.”

## 3:05–3:50 · Explainability and Scenario Simulator

“The Explainability page shows how disturbing an input changes model error. These comparisons describe model behavior, and related inputs can share importance. The scenario simulator addresses a different question. If transaction volume remained fixed and the listed price changed, how would that change the baseline revenue estimate? Here I increase the unit price and the dashboard updates revenue while keeping the same expected transaction count. This is an accounting calculation. Measuring how users react to price would require observed dated price changes or a controlled test.”

## 3:50–4:35 · Instructor Analytics and closing

“Instructor Analytics describes historical activity by experience, recorded rating and expertise. Multiple teachers appear in transactions for the same course, and future assignments are unavailable. The main business findings are that the top three categories account for about 61 percent of recorded revenue and that simple forecasting benchmarks remain competitive. I would use this dashboard for short-term monitoring, review revenue exposure across categories and collect more periods with enrollment and course availability information. The project packages the original-source workflow, validated forecasts, a dashboard, and an aggregate deployment build.”
