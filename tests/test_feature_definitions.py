import pandas as pd
import pytest

from src.features import (
    build_features,
    enrollment_frequency,
    learning_depth_index,
    parse_transaction_dates,
)


def test_enrollment_frequency_is_defined_per_30_days():
    counts = pd.Series([1, 2, 12])
    spans = pd.Series([0, 60, 365])

    result = enrollment_frequency(counts, spans)

    assert result.tolist() == [1.0, 1.0, 0.9863]


def test_learning_depth_index_uses_ols_slope_including_intermediate_courses():
    levels = pd.Series(["Beginner", "Intermediate", "Advanced", "Advanced"])
    assert learning_depth_index(levels) == pytest.approx(0.7)

    oscillating = pd.Series(["Advanced", "Beginner", "Advanced", "Beginner"])
    late_drop = pd.Series(["Advanced", "Advanced", "Advanced", "Beginner"])
    assert learning_depth_index(oscillating) == pytest.approx(-0.4)
    assert learning_depth_index(late_drop) == pytest.approx(-0.6)
    assert learning_depth_index(oscillating) != learning_depth_index(late_drop)


def test_learning_depth_index_handles_stable_and_short_levels():
    assert learning_depth_index(pd.Series(["Intermediate", "Intermediate"])) == 0.0
    assert learning_depth_index(pd.Series(["Advanced"])) == 0.0
    assert learning_depth_index(pd.Series([], dtype=object)) == 0.0
    assert learning_depth_index(
        pd.Series(["Beginner", "Expert", "Advanced"])
    ) == pytest.approx(1.0)


def test_parse_transaction_dates_handles_iso_datetime_and_mixed_formats():
    iso_dt = parse_transaction_dates(
        pd.Series(["2025-01-05 12:00:00", "2025-01-06 08:30:00"])
    )
    assert iso_dt.dt.month.tolist() == [1, 1]
    assert iso_dt.dt.day.tolist() == [5, 6]

    mixed = parse_transaction_dates(pd.Series(["2025-01-05", "15/01/2025", None]))
    assert mixed.iloc[0] == pd.Timestamp("2025-01-05")
    assert mixed.iloc[1] == pd.Timestamp("2025-01-15")
    assert pd.isna(mixed.iloc[2])

    dmy = parse_transaction_dates(pd.Series(["02/06/2025", "13/01/2025"]))
    assert dmy.iloc[0] == pd.Timestamp("2025-06-02")
    assert dmy.iloc[1] == pd.Timestamp("2025-01-13")


def test_build_features_handles_ties_and_zero_activity_users(tmp_path):
    pd.DataFrame(
        [
            ("u1", 20, "Female"),
            ("u2", 22, "Male"),
        ],
        columns=["UserID", "Age", "Gender"],
    ).to_csv(tmp_path / "Users.csv", index=False)
    pd.DataFrame(
        [
            ("C1", "Programming", "Beginner", "Free", 0.0, 4.5),
            ("C2", "Design", "Advanced", "Paid", 50.0, 4.2),
        ],
        columns=[
            "CourseID",
            "CourseCategory",
            "CourseLevel",
            "CourseType",
            "CoursePrice",
            "CourseRating",
        ],
    ).to_csv(tmp_path / "Courses.csv", index=False)
    pd.DataFrame(
        [
            ("T1", "u1", "C1", "2025-01-01", 0.0),
            ("T2", "u1", "C2", "2025-01-02", 50.0),
        ],
        columns=["TransactionID", "UserID", "CourseID", "TransactionDate", "Amount"],
    ).to_csv(tmp_path / "Transactions.csv", index=False)

    features = build_features(tmp_path).set_index("UserID")
    assert features.loc["u1", "preferred_category"] == "Tie"
    assert features.loc["u1", "preferred_level"] == "Tie"
    assert features.loc["u2", "average_courses_per_category"] == 0.0
    assert features.loc["u2", "learning_depth_index"] == 0.0
    assert "advanced_share" not in features.columns
    assert "TeacherName" not in features.columns
