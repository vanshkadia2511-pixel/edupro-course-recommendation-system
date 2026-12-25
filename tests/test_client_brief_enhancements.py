import pandas as pd
import pytest

from src.features import learning_depth_ratio
from src.modeling import (
    build_segment_comparison_summary,
    calculate_intra_cluster_similarity,
    cluster_repeat_learners,
    evaluate_categorical_encoding_impact,
)
from src.recommender import (
    build_learning_path,
    evaluate_hybrid_strategies,
    recommend_for_user,
)


def _sample_courses() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("C1", "Advanced Python", "Programming", "Beginner", "Free", 2.0),
            ("C2", "React for Beginners", "Web Development", "Advanced", "Free", 3.0),
            ("C3", "Data Science 101", "Data Science", "Beginner", "Free", 4.8),
            ("C4", "Intermediate SQL", "Data Science", "Intermediate", "Paid", 4.5),
            ("C5", "ML Capstone", "Machine Learning", "Advanced", "Paid", 4.9),
            ("C6", "Python Basics", "Programming", "Beginner", "Free", 1.5),
        ],
        columns=[
            "CourseID",
            "CourseName",
            "CourseCategory",
            "CourseLevel",
            "CourseType",
            "CourseRating",
        ],
    )


def test_learning_depth_ratio_bounds_and_formula():
    assert learning_depth_ratio(pd.Series(["Beginner", "Beginner"])) == 0.0
    assert learning_depth_ratio(pd.Series(["Beginner", "Advanced"])) == pytest.approx(0.5)
    assert learning_depth_ratio(pd.Series(["Advanced", "Advanced"])) == 1.0
    assert learning_depth_ratio(pd.Series(["Intermediate", "Intermediate"])) == 0.0
    assert learning_depth_ratio(pd.Series(["Beginner", "Intermediate", "Advanced", "Advanced"])) == pytest.approx(2 / 3, abs=1e-4)


def test_rating_weight_and_content_similarity_and_details():
    courses = _sample_courses()
    transactions = pd.DataFrame(
        [
            ("u1", "C3", "2025-01-01", "t1"),
            ("u1", "C4", "2025-01-02", "t2"),
            ("u2", "C6", "2025-01-01", "t3"),
            ("u3", "C5", "2025-01-01", "t4"),
        ],
        columns=["UserID", "CourseID", "TransactionDate", "TransactionID"],
    )
    recs = recommend_for_user(
        "u1",
        transactions,
        courses,
        limit=4,
        rating_weight=1.0,
        use_content_similarity=True,
        include_details=True,
    )
    assert {"content_score", "weighted_rating_term", "reason_text", "metadata_warning"}.issubset(recs.columns)
    assert recs["recommendation_basis"].str.contains("content similarity").all()
    assert recs["recommendation_basis"].str.contains("rating weighting").all()
    assert recs["content_score"].max() > 0


def test_build_learning_path_orders_stages_and_flags_mismatches():
    courses = _sample_courses()
    recs = courses[["CourseID", "CourseName", "CourseCategory", "CourseLevel"]].iloc[:3].copy()
    path = build_learning_path(recs, courses)
    assert path["stage_number"].is_monotonic_increasing
    c1_warn = path.loc[path["CourseID"].eq("C1"), "metadata_warning"].iloc[0]
    c2_warn = path.loc[path["CourseID"].eq("C2"), "metadata_warning"].iloc[0]
    assert "Beginner" in c1_warn or "Advanced" in c1_warn
    assert "Beginner" in c2_warn or "Advanced" in c2_warn


def test_evaluate_hybrid_strategies_reports_lift_proxy_and_caveat():
    courses = _sample_courses()
    transactions = pd.DataFrame(
        [
            ("u1", "C1", "2025-01-01", "t1"),
            ("u1", "C3", "2025-01-02", "t2"),
            ("u1", "C4", "2025-01-04", "t3"),
            ("u2", "C3", "2025-01-01", "t4"),
            ("u2", "C5", "2025-01-02", "t5"),
            ("u2", "C2", "2025-01-05", "t6"),
        ],
        columns=["UserID", "CourseID", "TransactionDate", "TransactionID"],
    )
    clusters = pd.DataFrame([("u1", 0), ("u2", 0)], columns=["UserID", "cluster"])
    profiles = pd.DataFrame([("u1", 1.0, 2.0), ("u2", 1.2, 1.8)], columns=["UserID", "f1", "f2"])
    out = evaluate_hybrid_strategies(
        transactions, courses, cluster_assignments=clusters, learner_profiles=profiles, cutoffs=(2,)
    )
    assert "engagement_lift_proxy" in out.columns
    assert "evaluation_note" in out.columns
    assert out["model"].str.contains("Full Hybrid").any()
    assert out["evaluation_note"].str.contains("Descriptive only").any()


def test_encoding_impact_and_segment_comparison_helpers():
    from pathlib import Path

    from src.features import build_features

    root = Path(__file__).resolve().parents[1]
    features = build_features(root / "data" / "raw")
    enc = evaluate_categorical_encoding_impact(features, k_values=range(2, 4))
    assert {"core_24_silhouette", "with_gender_encoded_silhouette", "adjusted_rand_vs_core"}.issubset(enc.columns)
    assert len(enc) == 2

    assignments, _ = cluster_repeat_learners(features, k=3)
    intra = calculate_intra_cluster_similarity(features, k=3)
    comp = build_segment_comparison_summary(features, assignments, intra)
    assert len(comp) == 3
    assert {"intra_cluster_cosine_sim", "top_categories", "mean_depth_ratio"}.issubset(comp.columns)
    assert comp["learner_count"].sum() == 1380
