import pandas as pd
import pytest

from src.recommender import (
    evaluate_hit_difference,
    evaluate_recommender_temporal_splits,
)


def sample_courses():
    return pd.DataFrame(
        [
            ("A", "Alpha", "Programming", 4.0),
            ("B", "Beta", "Programming", 4.0),
            ("C", "Gamma", "Design", 4.0),
            ("D", "Delta", "Design", 4.0),
        ],
        columns=["CourseID", "CourseName", "CourseCategory", "CourseRating"],
    )


def sample_predictions():
    return pd.DataFrame(
        [
            ("u1", "A", "", "2025-01-04", 2, ["C", "A"], ["A", "C"]),
            ("u2", "C", "", "2025-01-04", 2, ["C", "A"], ["A", "C"]),
        ],
        columns=[
            "UserID",
            "target_course",
            "target_category",
            "target_date",
            "training_enrolments",
            "popularity_top_10",
            "personalized_top_10",
        ],
    )


def test_hit_difference_reports_paired_uncertainty():
    predictions = sample_predictions()
    result = evaluate_hit_difference(predictions, cutoff=10, repetitions=100)

    assert len(result) == 1
    assert int(result.iloc[0]["users_evaluated"]) == 2
    assert float(result.iloc[0]["ci_lower"]) <= float(result.iloc[0]["difference"])
    assert float(result.iloc[0]["ci_upper"]) >= float(result.iloc[0]["difference"])
    assert 0.0 <= float(result.iloc[0]["two_sided_p_value"]) <= 1.0


def test_temporal_splits_return_one_row_per_split_and_cutoff():
    transactions = pd.DataFrame(
        [
            ("u1", "A", "2025-01-01", "t1"),
            ("u1", "B", "2025-03-01", "t2"),
            ("u1", "D", "2025-06-01", "t3"),
            ("u2", "C", "2025-01-01", "t4"),
            ("u2", "D", "2025-03-01", "t5"),
            ("u2", "A", "2025-06-01", "t6"),
        ],
        columns=["UserID", "CourseID", "TransactionDate", "TransactionID"],
    )
    courses = sample_courses()

    results = evaluate_recommender_temporal_splits(
        transactions,
        courses,
        split_dates=("2025-03-01",),
        cutoffs=(5, 10),
    )

    assert set(results["cutoff"]) == {5, 10}
    assert set(results["split_date"]) == {"2025-03-01"}
    assert "random_expected_hit_rate" in results.columns


def test_hit_difference_validates_inputs_and_empty_predictions():
    predictions = sample_predictions()
    with pytest.raises(ValueError, match="between 1 and 10"):
        evaluate_hit_difference(predictions, cutoff=0)
    with pytest.raises(ValueError, match="between 1 and 10"):
        evaluate_hit_difference(predictions, cutoff=11)
    with pytest.raises(ValueError, match=">= 1"):
        evaluate_hit_difference(predictions, cutoff=5, repetitions=0)

    empty_result = evaluate_hit_difference(predictions.iloc[0:0], cutoff=10)
    assert int(empty_result.iloc[0]["users_evaluated"]) == 0
    assert pd.isna(empty_result.iloc[0]["two_sided_p_value"])
