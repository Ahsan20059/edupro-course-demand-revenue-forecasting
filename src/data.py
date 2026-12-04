"""Workbook discovery, quality controls and private analytical tables."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/EduPro Online Platform.xlsx"
METRICS = ROOT / "artifacts/metrics"
PROCESSED = ROOT / "data/processed"
FORECASTS = ROOT / "artifacts/forecasts"
MODELS = ROOT / "artifacts/models"
DOCS = ROOT / "docs"
KEYS = {
    "courses": {"CourseID", "CourseName", "CourseCategory", "CourseType", "CourseLevel",
                "CoursePrice", "CourseDuration", "CourseRating"},
    "teachers": {"TeacherID", "Expertise", "YearsOfExperience", "TeacherRating"},
    "transactions": {"TransactionID", "CourseID", "TransactionDate", "Amount"},
    "users": {"UserID", "UserName", "Email"},
}
GRAIN = "W-TUE"


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def discover(sheets):
    roles = {}
    for role, columns in KEYS.items():
        matches = [name for name, frame in sheets.items() if columns <= set(frame)]
        if len(matches) > 1 or (not matches and role in {"courses", "transactions"}):
            raise ValueError(f"Expected one {role} sheet by schema; found {matches}.")
        if matches:
            roles[role] = matches[0]
    return roles


def key(series):
    return series.astype("string").str.strip().replace("", pd.NA)


def validate(sheets):
    roles = discover(sheets)
    profile = {
        "roles": roles,
        "sheets": {name: {"rows": len(frame), "columns": len(frame.columns),
                          "fields": {col: str(dtype) for col, dtype in frame.dtypes.items()},
                          "missing": frame.isna().sum().astype(int).to_dict(),
                          "duplicates": int(frame.duplicated().sum())}
                   for name, frame in sheets.items()}
    }
    courses = sheets[roles["courses"]].copy()
    tx = sheets[roles["transactions"]].copy()
    teachers = sheets[roles["teachers"]].copy() if "teachers" in roles else pd.DataFrame()
    for frame, identifier in [(courses, "CourseID"), (teachers, "TeacherID"), (tx, "TransactionID")]:
        if identifier in frame:
            frame[identifier] = key(frame[identifier])
    for identifier in ("CourseID", "TeacherID", "UserID"):
        if identifier in tx:
            tx[identifier] = key(tx[identifier])
    for column in ["CourseCategory", "CourseLevel", "CourseType"]:
        courses[column] = key(courses[column])
    duplicates = int(tx.TransactionID.duplicated().sum())
    deduplicated = tx.drop_duplicates()
    date_field = tx.TransactionDate
    if not pd.api.types.is_datetime64_any_dtype(date_field):
        date_field = date_field.where(date_field.map(lambda value: not isinstance(value, (int, float, np.number))))
    dates = pd.to_datetime(date_field, errors="coerce", format="mixed")
    amount = pd.to_numeric(tx.Amount, errors="coerce")
    normalized = courses.CourseCategory.dropna().str.casefold()
    quality = {
        "duplicate_transaction_ids": duplicates,
        "exact_transaction_duplicates_removed": len(tx) - len(deduplicated),
        "invalid_transaction_ids": int(tx.TransactionID.isna().sum()),
        "invalid_course_identifiers": int(courses.CourseID.isna().sum()),
        "invalid_teacher_identifiers": int(teachers.TeacherID.isna().sum()) if "TeacherID" in teachers else None,
        "invalid_dates": int(dates.isna().sum()),
        "invalid_amounts": int((~np.isfinite(amount)).sum()),
        "negative_amounts": int(amount.lt(0).sum()),
        "zero_amounts": int(amount.eq(0).sum()),
        "zero_price_courses": int(pd.to_numeric(courses.CoursePrice, errors="coerce").eq(0).sum()),
        "missing_course_ratings": int(courses.CourseRating.isna().sum()),
        "missing_teacher_ratings": int(teachers.TeacherRating.isna().sum()) if "TeacherRating" in teachers else None,
        "category_case_variants": int(courses.CourseCategory.nunique() - normalized.nunique()),
        "unmatched_course_ids": int((~tx.CourseID.isin(courses.CourseID)).sum()),
        "unmatched_teacher_ids": int((~tx.TeacherID.isin(teachers.TeacherID)).sum())
        if "TeacherID" in tx and "TeacherID" in teachers else None,
        "repeated_user_course_pairs": int(tx.duplicated(["UserID", "CourseID"]).sum()) if "UserID" in tx else None,
        "currency": sorted(tx.Currency.dropna().astype(str).unique()) if "Currency" in tx else None,
    }
    if "users" in roles and "UserID" in tx:
        users = key(sheets[roles["users"]].UserID)
        quality["unmatched_user_ids"] = int((~tx.UserID.isin(users)).sum())
        quality["user_key_unique"] = bool(users.notna().all() and users.is_unique)
    if (quality["invalid_transaction_ids"] or quality["invalid_course_identifiers"] or
            quality["invalid_dates"] or quality["invalid_amounts"] or quality["unmatched_course_ids"] or
            not courses.CourseID.is_unique or not deduplicated.TransactionID.is_unique or
            courses.CourseCategory.isna().any() or quality["category_case_variants"] or
            (quality["currency"] is not None and len(quality["currency"]) > 1)):
        raise ValueError(f"Source failed transaction/course key, amount, date, currency or category checks: {quality}")
    tx = deduplicated.assign(TransactionDate=dates.loc[deduplicated.index], Amount=amount.loc[deduplicated.index])
    merged = tx.merge(courses, on="CourseID", validate="many_to_one")
    teaching = ("TeacherID" in tx and "TeacherID" in teachers and teachers.TeacherID.is_unique
                and not quality["invalid_teacher_identifiers"] and not quality["unmatched_teacher_ids"])
    if teaching:
        attributes = ["TeacherID", "Expertise", "YearsOfExperience", "TeacherRating"]
        merged = merged.merge(teachers[attributes], on="TeacherID", validate="many_to_one")
        quality["teachers_per_course_min"] = int(merged.groupby("CourseID").TeacherID.nunique().min())
        quality["teachers_per_course_max"] = int(merged.groupby("CourseID").TeacherID.nunique().max())
    if len(merged) != len(tx) or not np.isclose(merged.Amount.sum(), tx.Amount.sum(), rtol=0, atol=1e-7):
        raise ValueError("Join failed revenue and transaction count reconciliation.")
    merged["Week"] = merged.TransactionDate.dt.to_period(GRAIN).dt.start_time
    observed = merged.groupby("CourseID").Week.nunique()
    quality.update({
        "raw_revenue": round(float(amount.sum()), 8),
        "validated_revenue": round(float(tx.Amount.sum()), 8),
        "joined_revenue": round(float(merged.Amount.sum()), 8),
        "raw_transactions": len(sheets[roles["transactions"]]),
        "joined_transactions": len(merged),
        "first_date": str(tx.TransactionDate.min().date()),
        "last_date": str(tx.TransactionDate.max().date()),
        "week_count": merged.Week.nunique(),
        "courses_without_transactions": len(courses) - len(observed),
        "min_observed_weeks_per_active_course": int(observed.min()),
        "matches_snapshot_price": int(merged.Amount.eq(merged.CoursePrice).sum()),
        "transaction_teacher_join": bool(teaching),
        "direct_course_teacher_key": "TeacherID" in courses,
    })
    profile["quality"] = quality
    return courses, teachers, merged, profile


def load(path=RAW):
    with pd.ExcelFile(path, engine="openpyxl") as workbook:
        sheets = {name: workbook.parse(name) for name in workbook.sheet_names}
    courses, teachers, rows, profile = validate(sheets)
    profile["source_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return courses, teachers, rows, profile


def prepare(path=RAW, output=PROCESSED):
    courses, teachers, tx, profile = load(path)
    output.mkdir(parents=True, exist_ok=True)
    courses.to_csv(output / "courses.csv", index=False)
    if len(teachers):
        teachers[["TeacherID", "Expertise", "YearsOfExperience", "TeacherRating"]].to_csv(output / "teachers.csv", index=False)
    columns = ["CourseID", "TransactionDate", "Amount", "Week"]
    if profile["quality"]["transaction_teacher_join"]:
        columns += ["TeacherID"]
    tx[columns].to_csv(output / "activity.csv", index=False)
    dump(output / "quality.json", profile)
    return courses, teachers, tx, profile
