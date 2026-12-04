"""Small synthetic workbook fixtures used only for unit tests."""
import pandas as pd
import pytest

from src.data import discover, load, validate


@pytest.fixture
def workbook():
    courses = pd.DataFrame({
        "CourseID": ["C1"], "CourseName": ["Synthetic course"], "CourseCategory": ["Example"],
        "CourseType": ["Paid"], "CourseLevel": ["New"], "CoursePrice": [20.0], "CourseDuration": [9],
        "CourseRating": [None],
    })
    teachers = pd.DataFrame({"TeacherID": ["T1"], "Expertise": ["Example"],
                             "YearsOfExperience": [5], "TeacherRating": [None]})
    tx = pd.DataFrame({
        "TransactionID": ["X1", "X2"], "CourseID": ["C1", "C1"], "TeacherID": ["T1", "T1"],
        "TransactionDate": ["2025-01-07", "2025-01-08"], "Amount": [20.0, -2.0],
    })
    return {"Copy 2": teachers, "Roster": courses, "Copy 1": tx}


def test_discovery_excel_and_reconciliation(workbook, tmp_path):
    path = tmp_path / "synthetic.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, frame in workbook.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
    _, _, tx, profile = load(path)
    assert profile["roles"]["transactions"] == "Copy 1"
    assert profile["roles"]["teachers"] == "Copy 2"
    assert tx.Week.dt.day.tolist() == [1, 8]
    assert profile["quality"]["transaction_teacher_join"]
    assert profile["quality"]["joined_revenue"] == 18
    assert profile["quality"]["missing_course_ratings"] == 1
    assert "source_sha256" in profile


def test_ambiguous_layout(workbook):
    workbook["Another roster"] = workbook["Roster"]
    with pytest.raises(ValueError, match="Expected one courses"):
        discover(workbook)


@pytest.mark.parametrize("field,value,marker", [
    ("TransactionDate", "invalid date", "invalid_dates"),
    ("CourseID", "missing key", "unmatched_course_ids"),
    ("Amount", "not money", "invalid_amounts"),
    ("TransactionID", None, "invalid_transaction_ids"),
])
def test_bad_transaction_inputs(workbook, field, value, marker):
    workbook["Copy 1"][field] = workbook["Copy 1"][field].astype(object)
    workbook["Copy 1"].loc[0, field] = value
    with pytest.raises(ValueError, match=marker):
        validate(workbook)


def test_exact_duplicate_and_conflicting_key(workbook):
    original = workbook["Copy 1"]
    workbook["Copy 1"] = pd.concat([original, original.iloc[:1]], ignore_index=True)
    _, _, rows, profile = validate(workbook)
    assert len(rows) == 2
    assert profile["quality"]["exact_transaction_duplicates_removed"] == 1
    workbook["Copy 1"].loc[2, "Amount"] = 21
    with pytest.raises(ValueError, match="duplicate_transaction_ids"):
        validate(workbook)


def test_invalid_lookup_keys_prevent_fanout(workbook):
    workbook["Copy 2"] = pd.concat([workbook["Copy 2"]] * 2)
    _, _, rows, profile = validate(workbook)
    assert len(rows) == 2 and rows.Amount.sum() == 18
    assert not profile["quality"]["transaction_teacher_join"]
    workbook["Roster"] = pd.concat([workbook["Roster"]] * 2)
    with pytest.raises(ValueError, match="key"):
        validate(workbook)
