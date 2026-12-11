import pandas as pd

from src.recommender import evaluate_recommender, recommend_for_user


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
    assert set(metrics["model"]) == {"Popularity", "Category-personalized"}


def test_evaluation_reports_precision_and_category_match_proxy():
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

    assert {"precision_at_k", "category_match_lift_proxy"}.issubset(metrics.columns)