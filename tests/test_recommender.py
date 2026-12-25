import pandas as pd
import pytest

from src.recommender import (
    NON_BEHAVIORAL_PROFILE_COLUMNS,
    evaluate_recommender,
    recommend_for_user,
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


def test_recommendations_exclude_seen_courses_and_use_history_category():
    courses = sample_courses()
    transactions = pd.DataFrame(
        [("u1", "A"), ("u1", "B"), ("u2", "A"), ("u2", "C"), ("u2", "D")],
        columns=["UserID", "CourseID"],
    )

    recommendations = recommend_for_user("u1", transactions, courses, limit=2)

    assert recommendations["CourseID"].tolist() == ["C", "D"]
    assert not set(recommendations["CourseID"]).intersection({"A", "B"})
    assert recommendations["confidence"].eq("Provisional").all()


def test_single_enrolment_uses_low_confidence_popularity_fallback():
    courses = sample_courses()
    transactions = pd.DataFrame(
        [("u1", "A"), ("u2", "C"), ("u3", "C"), ("u4", "D")],
        columns=["UserID", "CourseID"],
    )

    recommendations = recommend_for_user("u1", transactions, courses, limit=2)

    assert recommendations["CourseID"].tolist()[0] == "C"
    assert recommendations["confidence"].eq("Low").all()
    assert recommendations["recommendation_basis"].eq("Popularity fallback").all()
    assert "A" not in recommendations["CourseID"].tolist()


def test_integer_learner_id_is_supported():
    courses = sample_courses()
    transactions = pd.DataFrame(
        [(1, "A"), (1, "B"), (2, "C")],
        columns=["UserID", "CourseID"],
    )

    recommendations = recommend_for_user(1, transactions, courses, limit=2)

    assert len(recommendations) == 2
    assert not set(recommendations["CourseID"]).intersection({"A", "B"})


def test_formatted_learner_id_is_supported():
    courses = sample_courses()
    transactions = pd.DataFrame(
        [("U00003", "A"), ("U00003", "B"), ("U00004", "C")],
        columns=["UserID", "CourseID"],
    )

    recommendations = recommend_for_user("U00003", transactions, courses, limit=2)

    assert len(recommendations) == 2
    assert not set(recommendations["CourseID"]).intersection({"A", "B"})


def test_evaluation_uses_strictly_prior_history_and_popularity():
    courses = sample_courses()
    transactions = pd.DataFrame(
        [
            ("u1", "A", "2025-01-01", "t1"),
            ("u1", "B", "2025-01-02", "t2"),
            ("u1", "D", "2025-01-04", "t3"),
            ("u2", "C", "2025-01-01", "t4"),
            ("u2", "D", "2025-01-05", "t5"),
            ("u3", "C", "2025-01-02", "t6"),
        ],
        columns=["UserID", "CourseID", "TransactionDate", "TransactionID"],
    )

    metrics, predictions = evaluate_recommender(transactions, courses, cutoffs=(1,))

    assert len(predictions) == 1
    assert predictions.iloc[0]["training_enrolments"] == 2
    assert predictions.iloc[0]["target_course"] == "D"
    assert predictions.iloc[0]["popularity_top_10"][0] == "C"
    assert not {"A", "B"}.intersection(predictions.iloc[0]["popularity_top_10"])
    assert not {"A", "B"}.intersection(predictions.iloc[0]["personalized_top_10"])
    assert set(metrics["model"]) == {
        "Uniform-random (expected)",
        "Rating",
        "Popularity",
        "Category-personalized",
    }


def test_evaluation_reports_precision_and_category_match_rate():
    courses = sample_courses()
    transactions = pd.DataFrame(
        [
            ("u1", "A", "2025-01-01", "t1"),
            ("u1", "B", "2025-01-02", "t2"),
            ("u1", "D", "2025-01-04", "t3"),
        ],
        columns=["UserID", "CourseID", "TransactionDate", "TransactionID"],
    )

    metrics, _ = evaluate_recommender(transactions, courses, cutoffs=(1,))

    assert {"precision_at_k", "category_match_rate"}.issubset(metrics.columns)


def test_recommend_for_user_edge_cases():
    courses = sample_courses()
    transactions = pd.DataFrame(
        [
            ("u1", "A", "2025-01-01"),
            ("u1", "A", "2025-01-02"),
            ("u2", "C", "2025-01-01"),
            ("u3", "D", "2025-01-02"),
        ],
        columns=["UserID", "CourseID", "TransactionDate"],
    )

    with pytest.raises(ValueError, match="non-negative"):
        recommend_for_user("u1", transactions, courses, limit=-1)

    empty = recommend_for_user("u1", transactions, courses, limit=0)
    assert empty.empty
    assert list(empty.columns) == [
        "CourseID",
        "CourseName",
        "CourseCategory",
        "confidence",
        "recommendation_basis",
    ]

    # Duplicate enrolment of the same course counts as 1 distinct course (sparse)
    sparse = recommend_for_user("u1", transactions, courses, limit=2)
    assert sparse["confidence"].eq("Low").all()
    assert "A" not in sparse["CourseID"].tolist()

    # Duplicate UserID + non-RangeIndex learner_profiles and NaN cluster must not crash
    profiles = pd.DataFrame(
        [("u1", 1.0), ("u1", 1.0), ("u2", 2.0)],
        columns=["UserID", "score"],
        index=[10, 20, 30],
    )
    clusters = pd.DataFrame([("u1", float("nan"))], columns=["UserID", "cluster"])
    recs = recommend_for_user(
        "u1",
        transactions,
        courses,
        limit=2,
        cluster_assignments=clusters,
        learner_profiles=profiles,
    )
    assert len(recs) == 2
    assert recs["confidence"].eq("Low").all()

    # Repeat learner with learner_profiles includes similar-learner basis label
    repeat_tx = pd.DataFrame(
        [
            ("u1", "A", "2025-01-01"),
            ("u1", "B", "2025-01-02"),
            ("u2", "C", "2025-01-01"),
        ],
        columns=["UserID", "CourseID", "TransactionDate"],
    )
    repeat_recs = recommend_for_user(
        "u1",
        repeat_tx,
        courses,
        limit=2,
        learner_profiles=profiles,
    )
    assert repeat_recs["recommendation_basis"].str.contains("similar-learner").all()

    # Duplicate CourseID, empty courses, duplicate cluster UserID, and zero similar signal
    assert "Age" in NON_BEHAVIORAL_PROFILE_COLUMNS
    dup_courses = pd.concat([courses, courses.iloc[[0]]], ignore_index=True)
    dup_recs = recommend_for_user("u1", repeat_tx, dup_courses, limit=2)
    assert len(dup_recs) == 2

    empty_courses = recommend_for_user("u1", repeat_tx, courses.iloc[0:0], limit=2)
    assert empty_courses.empty

    dup_clusters = pd.DataFrame([("u1", 0), ("u1", -1), ("u2", 0)], columns=["UserID", "cluster"])
    dup_cluster_recs = recommend_for_user(
        "u1", repeat_tx, courses, limit=2, cluster_assignments=dup_clusters
    )
    assert len(dup_cluster_recs) == 2

    no_sim_tx = pd.DataFrame(
        [("u1", "A", "2025-01-01"), ("u1", "B", "2025-01-02")],
        columns=["UserID", "CourseID", "TransactionDate"],
    )
    no_sim_recs = recommend_for_user(
        "u1", no_sim_tx, courses, limit=2, learner_profiles=profiles
    )
    assert not no_sim_recs["recommendation_basis"].str.contains("similar-learner").any()

    # Invalid cutoffs and distinct-course history enforcement in evaluate_recommender
    for bad_cutoffs in ((), (0,), (11,), (True,)):
        with pytest.raises(ValueError, match="between 1 and 10"):
            evaluate_recommender(repeat_tx, courses, cutoffs=bad_cutoffs)

    repeat_same_course_tx = pd.DataFrame(
        [
            ("u1", "A", "2025-01-01", "t1"),
            ("u1", "A", "2025-01-02", "t2"),
            ("u1", "C", "2025-01-03", "t3"),
        ],
        columns=["UserID", "CourseID", "TransactionDate", "TransactionID"],
    )
    _, repeat_preds = evaluate_recommender(
        repeat_same_course_tx, courses, cutoffs=(2,)
    )
    assert repeat_preds.empty