"""Reproducible EDA, result figures and PDF report layouts."""
from html import escape
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image as RasterImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.pagesizes import A4
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.data import DOCS, FORECASTS, METRICS, ROOT, dump, load
from src.forecasting import LABELS

FIGURES = ROOT / "artifacts/figures"
PURPLE = "#7257D9"
DARK = "#20243A"


def analyze(courses, teachers, rows):
    totals = rows.groupby("CourseID").Amount.agg(Transactions="size", Revenue="sum")
    catalog = courses.merge(totals, on="CourseID", how="left", validate="one_to_one")
    catalog[["Transactions", "Revenue"]] = catalog[["Transactions", "Revenue"]].fillna(0)
    category = catalog.groupby("CourseCategory").agg(
        Transactions=("Transactions", "sum"), Revenue=("Revenue", "sum"),
        Courses=("CourseID", "size"), MeanPrice=("CoursePrice", "mean")
    ).sort_values("Revenue", ascending=False)
    numeric = ["CoursePrice", "CourseDuration", "CourseRating", "Transactions", "Revenue"]
    correlations = catalog[numeric].corr(method="spearman")
    summary = {
        "course_types": catalog.CourseType.value_counts().to_dict(),
        "course_levels": catalog.CourseLevel.value_counts().to_dict(),
        "mean_price": float(catalog.CoursePrice.mean()), "median_price": float(catalog.CoursePrice.median()),
        "median_duration": float(catalog.CourseDuration.median()), "mean_course_rating": float(catalog.CourseRating.mean()),
        "mean_teacher_rating": float(teachers.TeacherRating.mean()), "median_teacher_experience": float(teachers.YearsOfExperience.median()),
        "top_three_revenue_share": float(category.Revenue.head(3).sum() / category.Revenue.sum()),
        "top_category": str(category.index[0]), "top_category_revenue": float(category.Revenue.iloc[0]),
        "top_demand_category": str(category.Transactions.idxmax()), "top_demand_count": int(category.Transactions.max()),
        "highest_revenue_course_share": float(catalog.Revenue.max() / category.Revenue.sum()),
        "spearman_price_demand": float(correlations.loc["CoursePrice", "Transactions"]),
        "spearman_price_revenue": float(correlations.loc["CoursePrice", "Revenue"]),
        "spearman_duration_demand": float(correlations.loc["CourseDuration", "Transactions"]),
        "spearman_rating_demand": float(correlations.loc["CourseRating", "Transactions"]),
        "exact_expertise_match_share": float(rows.Expertise.str.casefold().eq(rows.CourseCategory.str.casefold()).mean()),
    }
    return catalog, category, correlations, summary


def figure(name, draw, size=(8.5, 3.1)):
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": DARK,
                         "text.color": DARK, "font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#C8CBDB", "grid.color": "#E8EAF2", "figure.dpi": 210}):
        fig = plt.figure(figsize=size, layout="constrained", facecolor="white")
        draw(fig)
        fig.savefig(FIGURES / f"{name}.png")
        plt.close(fig)


def make_figures(catalog, category, teachers, tx, platform, test, importance, correlations):
    def category_chart(fig):
        axes = fig.subplots(1, 2)
        for ax, col, label in zip(axes, ["Revenue", "Transactions"], ["Recorded revenue (units)", "Transactions"]):
            data = category.sort_values(col)
            ax.barh(data.index, data[col], color=PURPLE)
            ax.set_xlabel(label)
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.set_axisbelow(True)
            ax.grid(axis="x")
    figure("category_mix", category_chart, (8.6, 3.8))

    def history_chart(fig):
        ax = fig.subplots()
        weekly = tx.groupby("Week").Amount.agg(Demand="size", Revenue="sum")
        ax.plot(weekly.index, weekly.Revenue, color=PURPLE, label="Recorded revenue", lw=2)
        ax.fill_between(weekly.index, 0, weekly.Revenue, color="#EDE9FE", alpha=.7)
        anchor = pd.concat([weekly[["Revenue"]].tail(1), platform.set_index("Week")[["Revenue"]]])
        ax.plot(anchor.index, anchor.Revenue, "--o", color="#5941B8", ms=4, lw=1.7, label="Point forecast")
        ax.axvline(platform.Week.min(), color="#969BAD", ls=":")
        ax.set_ylabel("Dataset currency units")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y")
        ax.legend(frameon=False, ncol=2, loc="upper left")
    figure("revenue_forecast", history_chart)

    def diagnostic_chart(fig):
        axes = fig.subplots(2, 2)
        for n, target in enumerate(["Demand", "Revenue"]):
            frame = test.loc[test.Target.eq(target)]
            low = min(frame.Actual.min(), frame.Predicted.min())
            high = max(frame.Actual.max(), frame.Predicted.max())
            axes[n, 0].scatter(frame.Actual, frame.Predicted, s=10, color=PURPLE, alpha=.32, edgecolors="none")
            axes[n, 0].plot([low, high], [low, high], ":", color="#73788C")
            axes[n, 0].set(xlabel=f"{target} actual", ylabel=f"{target} predicted")
            axes[n, 1].hist(frame.Predicted - frame.Actual, bins=24, color=PURPLE)
            axes[n, 1].axvline(0, color="#20243A", ls=":")
            axes[n, 1].set(xlabel=f"{target} residual", ylabel="Course-weeks")
    figure("held_out_diagnostics", diagnostic_chart, (8.5, 4.5))

    def importance_chart(fig):
        axes = fig.subplots(1, 2)
        for ax, target in zip(axes, ["Demand", "Revenue"]):
            data = importance.loc[importance.Target.eq(target)].nlargest(6, "MAE increase").sort_values("MAE increase")
            ax.barh(data.Feature.map(LABELS), data["MAE increase"], color=PURPLE)
            ax.set_xlabel(f"{target} MAE increase")
            ax.axvline(0, color="#969BAD", lw=.8)
    figure("permutation_importance", importance_chart, (9.7, 3.05))

    def distributions(fig):
        axes = fig.subplots(2, 4)
        components = [
            (catalog.CoursePrice, "Listed price"), (catalog.CourseDuration, "Duration"),
            (catalog.CourseRating, "Course rating"), (teachers.TeacherRating, "Instructor rating"),
            (teachers.YearsOfExperience, "Instructor experience"), (catalog.Revenue, "Course revenue"),
            (catalog.Transactions, "Course transactions"), (tx.groupby("Week").size(), "Weekly transactions"),
        ]
        for ax, (column, label) in zip(axes.flat, components):
            ax.hist(column, bins=11, color=PURPLE)
            ax.set_xlabel(label)
    figure("distributions", distributions, (9.7, 4.8))

    def correlations_chart(fig):
        ax = fig.subplots()
        graph = ax.imshow(correlations, vmin=-1, vmax=1, cmap="PuOr", aspect="auto")
        labels = [name.replace("Course", "") for name in correlations.columns]
        ax.set_xticks(range(len(labels)), labels=labels)
        ax.set_yticks(range(len(labels)), labels=labels)
        for (row, col), value in np.ndenumerate(correlations.to_numpy()):
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > .65 else DARK)
        fig.colorbar(graph, ax=ax, fraction=.05)
    figure("rank_correlations", correlations_chart)

    def architecture(fig):
        ax = fig.subplots()
        ax.set_axis_off()
        steps = ["Original\nworkbook", "Validated joins\n& weekly panel", "Direct models\n& backtests", "Forecasts, app\n& reports"]
        for n, caption in enumerate(steps):
            x = .11 + n * .26
            ax.text(x, .55, caption, ha="center", va="center", transform=ax.transAxes,
                    bbox={"boxstyle": "round,pad=.65", "fc": "#EDE9FE", "ec": PURPLE})
            if n < len(steps) - 1:
                ax.annotate("", xy=(x + .18, .55), xytext=(x + .10, .55), xycoords="axes fraction",
                            arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 1.6})
    figure("architecture", architecture, (8.5, 1.15))


class Publication:
    def __init__(self, label):
        self.label = label
        self.flow = []
        self.markdown = []
        self.styles = {
            "title": ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=colors.HexColor(DARK), spaceAfter=12),
            "heading": ParagraphStyle("Heading", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=colors.HexColor("#5941B8"), spaceBefore=10, spaceAfter=6, keepWithNext=True),
            "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.4, leading=15.4, alignment=TA_LEFT, textColor=colors.HexColor(DARK), spaceAfter=7),
            "caption": ParagraphStyle("Caption", fontName="Helvetica-Oblique", fontSize=8.6, leading=11.2, textColor=colors.HexColor("#555B72"), spaceAfter=8),
        }

    def add(self, text, kind="body"):
        typography = text.replace("–", "-").replace("—", "-").replace("×", "x").replace("α", "alpha").replace("²", "<super>2</super>")
        if "<super>" in typography:
            rendered = escape(typography).replace("&lt;super&gt;", "<super>").replace("&lt;/super&gt;", "</super>")
        else:
            rendered = escape(typography)
        self.flow.append(Paragraph(rendered, self.styles[kind]))
        prefix = {"title": "# ", "heading": "## ", "body": "", "caption": "*"}[kind]
        self.markdown.append(prefix + text + ("*" if kind == "caption" else ""))

    def chart(self, name, caption, width=165 * mm):
        path = FIGURES / f"{name}.png"
        with RasterImage.open(path) as raster:
            height = width * raster.height / raster.width
        self.flow.append(Image(str(path), width=width, height=height))
        self.markdown.append(f"![{caption}](../artifacts/figures/{name}.png)")
        self.add(caption, "caption")

    def table(self, headings, rows, widths=None):
        rows = list(rows)
        elements = [list(headings), *[list(row) for row in rows]]
        ascii_rows = [[str(value).replace("×", "x").replace("α", "alpha") for value in row] for row in elements]
        table = Table(ascii_rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDE9FE")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F7FB")]),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(DARK)),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LINEBELOW", (0, 0), (-1, 0), .4, colors.HexColor("#D8D8EB")),
        ]))
        self.flow.extend([table, Spacer(1, 7)])
        self.markdown.append("\n".join(["| " + " | ".join(headings) + " |",
                                         "| " + " | ".join("---" for _ in headings) + " |",
                                         *["| " + " | ".join(map(str, row)) + " |" for row in rows]]))

    def next_page(self):
        self.flow.append(PageBreak())

    def footer(self, canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#E8EAF2"))
        canvas.line(21 * mm, 16 * mm, 189 * mm, 16 * mm)
        canvas.setFont("Helvetica", 8.2)
        canvas.setFillColor(colors.HexColor("#555B72"))
        canvas.drawString(21 * mm, 11.5 * mm, self.label)
        canvas.drawRightString(189 * mm, 11.5 * mm, str(doc.page))

    def write(self, markdown_path, pdf_path):
        markdown_path.write_text("\n\n".join(self.markdown) + "\n")
        document = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=21*mm,
                                     leftMargin=21*mm, topMargin=19*mm, bottomMargin=22*mm,
                                     title=self.markdown[0][2:], author="[Author name]")
        document.build(self.flow, onFirstPage=self.footer, onLaterPages=self.footer)


def comparison_rows(comparison, target):
    frame = comparison.loc[comparison.Target.eq(target) & comparison.Period.eq("Validation")].pivot(
        index="Model", columns="Horizon", values="MAE").sort_values(1)
    return [(name, f"{row[1]:,.3f}", f"{row[2]:,.3f}") for name, row in frame.iterrows()]


def performance_rows(results):
    return [(row["target"], row["horizon"], row["selected"],
             f'{row["test"]["MAE"]:,.3f}', f'{row["test"]["RMSE"]:,.3f}',
             f'{row["test"]["R²"]:.4f}', f'{row["test"]["WAPE"]:.1%}', f'{row["test"]["Bias"]:+,.2f}')
            for row in results]


def run():
    courses, teachers, tx, profile = load()
    catalog, category, correlations, stats = analyze(courses, teachers, tx)
    dump(METRICS / "eda.json", stats)
    category.to_csv(METRICS / "category_eda.csv")
    correlations.to_csv(METRICS / "eda_correlations.csv")
    quality = profile["quality"]
    evaluation = json.loads((METRICS / "evaluation.json").read_text())
    results = evaluation["results"]
    platform = pd.read_csv(FORECASTS / "platform.csv", parse_dates=["Week"])
    comparison = pd.read_csv(METRICS / "comparison.csv")
    full_test = pd.read_csv(METRICS / "backtest.csv")
    held_out = pd.concat([full_test.loc[full_test.Target.eq(row["target"]) & full_test.Horizon.eq(1) &
                                      full_test.Model.eq(row["selected"]) & full_test.Period.eq("Test")]
                          for row in results if row["horizon"] == 1])
    importance = pd.read_csv(METRICS / "importance.csv")
    make_figures(catalog, category, teachers, tx, platform, held_out, importance.loc[importance.Horizon.eq(1)], correlations)
    forecast_rows = [(str(row.Week.date()), str((row.Week + pd.Timedelta(days=6)).date()),
                      f"{row.Demand:,.1f}", f"{row.Revenue:,.2f}") for row in platform.itertuples()]
    forecast_table = ("Week starts", "Week ends", "Expected transactions", "Revenue (units)")
    report = Publication("EduPro Insights  |  Research paper")
    report.add("Predictive Modeling for Course Demand and Revenue Forecasting on EduPro", "title")
    report.add("[Author name]  |  Internship capstone  |  Research manuscript", "caption")
    report.add("Abstract", "heading")
    report.add(f"This study forecasts weekly transaction demand and recorded revenue using {len(tx):,} transactions across {len(courses)} courses in 2025. Five regression families compete with historical benchmarks under chronological validation. Lasso selected for both demand horizons achieves little improvement over the historical mean. The one-week random forest improves revenue MAE slightly, and the historical mean is selected at two weeks. Bottom-up forecasts reconcile across catalog levels. The short record and undocumented availability limit planning claims.")
    report.add("Keywords", "heading")
    report.add("transaction demand, recorded revenue, rolling forecast origin, hierarchical aggregation, leakage prevention")
    report.add("1. Introduction and objectives", "heading")
    report.add("EduPro needs short-range indicators for catalog and revenue planning. This study estimates the next one and two course-weeks, compares their forecast errors with simple historical rules, and aggregates course revenue through the 12 categories. Unified Mentor and Toronto Parks, Forestry & Recreation appear in the assignment context. The source does not establish ownership, affiliation or an official government dataset.")
    report.add("2. Background and problem statement", "heading")
    report.add("Time-aware benchmarks and chronological forecast origins matter because repeated observations from one course are related. Simple mean and last-observation forecasts provide context for any improvement. The targets are recorded activity, with demand defined as transaction count and revenue as the signed sum of transaction amounts.")
    report.chart("architecture", "Figure 1. System architecture from workbook to delivery.")
    report.add("3. Source records and reconciliation", "heading")
    report.add(f"Users (3,000 × 5), Teachers (60 × 7), Courses (60 × 8) and Transactions (10,000 × 7) were identified by schema. Unique lookup keys supported many-to-one joins for course and teacher attribution. The student key was validated without joining the Users table. Revenue reconciled at {quality['joined_revenue']:,.2f} units across {quality['joined_transactions']:,} rows.")
    report.next_page()
    report.add("4. Data preparation and exploratory analysis", "heading")
    report.add(f"From 1 January through 30 December 2025, the workbook records {quality['zero_amounts']:,} zero-amount transactions, {quality['zero_price_courses']} zero-price courses and no recorded negative amounts. No required course or transaction key is missing or unmatched. The workbook has no currency code, transaction-status, refund or enrollment record. All recorded amounts equal their course's listed snapshot price.")
    report.add(f"{stats['top_category']} generated {stats['top_category_revenue']:,.2f} units and the top three categories accounted for {stats['top_three_revenue_share']:.1%} of revenue. {stats['top_demand_category']} led observed demand with {stats['top_demand_count']:,} transactions. Instructors range across 12 recorded expertise labels, with median experience of {stats['median_teacher_experience']:.0f} years.")
    report.chart("category_mix", "Figure 2. Revenue and transaction volume by catalog category.")
    report.chart("distributions", "Figure 3. Catalog, instructor and historical activity distributions.", width=157*mm)
    report.add(f"Across courses, Spearman correlations with transaction demand were {stats['spearman_price_demand']:+.2f} for price, {stats['spearman_duration_demand']:+.2f} for duration and {stats['spearman_rating_demand']:+.2f} for rating. Price and recorded revenue correlate at {stats['spearman_price_revenue']:+.3f}. These are descriptive associations.")
    report.next_page()
    report.add("5. Feature engineering and leakage audit", "heading")
    report.add(f"The 52 Wednesday-to-Tuesday weeks form a {evaluation['panel_rows']:,}-row panel. Courses enter at first observed activity and are carried forward to the cutoff, with {evaluation['zero_course_weeks']} zero-activity course-weeks. The assumption is supported by active courses appearing in at least {quality['min_observed_weeks_per_active_course']} weeks. Delistings, launches and cancellations are unavailable.")
    report.add("At an origin, numeric features summarize the just-completed week, four-week averages and variability, expanding averages, realized amount per transaction, weekly demand change and weeks since first observed activity. Categories, levels and types are treated as stable catalog attributes. Prices, durations, ratings and instructor attributes lack historical snapshots and are excluded. The transaction-level instructor key supplies attribution only.")
    report.add("6. Experimental setup and model development", "heading")
    report.add("Two direct horizons map an origin to a target week at +1 or +2. Candidate fits use the first 30 source weeks, followed by validation and then a ten-week test block. One target week is embargoed at each boundary for the two-week experiment so each evaluated origin follows the training cutoff. Pooled validation MAE selects each target/horizon winner. A refit on pretest labels is frozen through the held-out evaluation, while features advance with observed origins. A separate expanding-window diagnostic refits the selected configuration at each test origin using only labels available then.")
    report.add("Linear regression, Ridge, Lasso, random forests and gradient boosting are compared with naive previous-week and historical-mean benchmarks. Numerical imputation and scaling, categorical imputation and one-hot encoding, and constant-feature removal fit only within each training split. Training-only correlations identify redundancy for interpretation.")
    report.chart("rank_correlations", "Figure 4. Descriptive course-level Spearman correlations.", width=150*mm)
    report.next_page()
    report.add("7. Validation comparison and held-out results", "heading")
    report.add("Validation MAE is pooled at course-week level. Lower values indicate better point accuracy in the target's own units.")
    demand = {name: (first, second) for name, first, second in comparison_rows(comparison, "Demand")}
    revenue = {name: (first, second) for name, first, second in comparison_rows(comparison, "Revenue")}
    report.table(("Candidate", "Demand +1", "Demand +2", "Revenue +1", "Revenue +2"),
                 [(name, *demand[name], *revenue[name]) for name in demand],
                 widths=[59*mm, 25*mm, 25*mm, 27*mm, 27*mm])
    report.add("Selected models on the held-out test", "heading")
    report.table(("Target", "Step", "Selected model", "MAE", "RMSE", "R²", "WAPE", "Bias"), performance_rows(results))
    report.next_page()
    report.add("8. Diagnostics and feature importance", "heading")
    report.add("Demand R² is near or below zero, with errors close to the historical mean. The one-week forest reduced MAE only slightly versus the historical mean (122.65 versus 123.13 units), while its RMSE was marginally higher. The historical mean itself won at two weeks. Pooled revenue R² reflects cross-course differences, including zero-price courses, and provides limited evidence about timing changes.")
    report.chart("held_out_diagnostics", "Figure 5. One-week forecast errors on the held-out course-week rows.")
    report.chart("permutation_importance", "Figure 6. Held-out MAE change after 12 shuffles per feature.", width=166*mm)
    report.add("Permutation tests show model reliance under perturbation. Correlated inputs can share importance and permutations can break realistic feature combinations. The dashboard also provides numeric sensitivity diagnostics for individual estimates.")
    report.next_page()
    report.add("9. Forecast and business implications", "heading")
    report.table(forecast_table, forecast_rows)
    report.chart("revenue_forecast", "Figure 7. Recorded weekly revenue and point forecasts after the workbook cutoff.")
    report.add("Track revenue exposure in the top three categories and review course-level errors before setting targets. Use demand estimates as a short-term activity reference alongside the historical mean. Use the simulator to inspect the mechanical effect of a price change at fixed demand. Pricing impact requires observed price variation or a controlled study. Add availability, enrollment IDs, complete payment status and more historical periods before extending the forecast horizon.")
    report.add("10. Limitations and responsible use", "heading")
    report.add("The single historical cycle and small number of independent origins preclude calibrated prediction intervals or claims about annual seasonality. Historical transaction attribution does not establish instructor effects or future assignments. Personal data stays in the local workbook and is excluded from the aggregate demo. Published access requires approval for the derived business aggregates.")
    report.add("11. Conclusion", "heading")
    report.add("The project supplies short-horizon point estimates and reconciled category totals. Simple benchmarks remain competitive. The results support monitoring and scenario discussion with clear limits on precision and interpretation.")
    report.add("References", "heading")
    report.add("Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.). OTexts. https://otexts.com/fpp3/")
    report.add("Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html")
    report.add("EduPro Online Platform workbook. Internship-supplied project data, transaction period 2025. Local source.")
    report.write(DOCS / "research_report.md", DOCS / "research_paper.pdf")

    brief = Publication("EduPro Insights  |  Executive summary")
    brief.add("EduPro Insights", "title")
    brief.add("Executive summary  |  Course demand and recorded revenue", "caption")
    brief.add("1. What the numbers show", "heading")
    brief.add(f"The source records {len(tx):,} transactions across {len(courses)} courses and 12 categories. Recorded revenue was {quality['joined_revenue']:,.2f} dataset currency units. {quality['zero_amounts']:,} transactions had a zero amount. The transaction count measures recorded activity and cannot establish unique enrollments. The workbook has no specified currency.")
    brief.add(f"{stats['top_category']} generated the most recorded revenue, at {stats['top_category_revenue']:,.2f} units. The three largest revenue categories accounted for {stats['top_three_revenue_share']:.1%} of the total. {stats['top_demand_category']} led volume with {stats['top_demand_count']} recorded transactions.")
    brief.add("2. Short-range outlook", "heading")
    brief.add("The models were compared on earlier weeks and evaluated on later weeks before forecasts were generated from the December 2025 cutoff.")
    brief.table(forecast_table, forecast_rows)
    brief.chart("revenue_forecast", "Weekly recorded revenue and point forecasts from the supplied workbook.")
    brief.add("Each projected revenue total is the sum of category and course estimates. The workbook ends on 30 December 2025. These projections describe the two weeks after that historical cutoff, with no later actuals available for comparison.")
    brief.next_page()
    brief.add("3. Forecast reliability", "heading")
    brief.add("The one-week demand model missed by 1.40 transactions per course on average, close to the historical mean. The one-week revenue model missed by 122.65 units per course, compared with 123.13 for the historical mean. At two weeks the historical mean was the selected revenue method. No calibrated range is provided because too few independent weeks are available.")
    brief.add("4. Planning and stewardship", "heading")
    brief.add("Catalog planning. Monitor the revenue concentration across the three leading categories. Review demand and revenue together because many courses are listed at zero price. Keep the historical mean visible as a benchmark as more records arrive.")
    brief.add("Pricing review. The simulator changes the unit price while holding forecast activity fixed. For an estimate of how learners respond to price, collect dated price changes or use a controlled trial.")
    brief.add("Instructor planning. The workbook links instructors to historical transactions, with several instructors associated with each course. Use the historical experience and expertise summaries alongside planned availability before allocating resources.")
    brief.add("Data collection. Record launch and availability dates, enrollment events, refunds, payment status and currency. Add later transaction periods so forecast reliability and changing demand patterns can be tested across seasons.")
    brief.add("Public reporting. The deployment package retains category-week aggregates and model diagnostics. Release those aggregates only after the data owner clears them for public use.")
    brief.write(DOCS / "executive_summary.md", DOCS / "executive_summary.pdf")
