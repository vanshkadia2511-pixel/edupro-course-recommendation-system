from pathlib import Path

import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]


def test_feature_table_is_complete_and_pii_free():
    features = build_features(ROOT / "data" / "raw")

    assert len(features) == 3000
    assert features["UserID"].is_unique
    assert features["enrolment_count"].sum() == 10000
    assert {"UserName", "Email", "TeacherID", "TeacherName", "PaymentMethod"}.isdisjoint(features.columns)
    assert "advanced_share" not in features.columns
    assert features[["UserID", "Age", "Gender", "enrolment_count", "total_spend"]].notna().all().all()


def test_processed_feature_output_has_expected_shape():
    output = pd.read_csv(ROOT / "data" / "processed" / "learner_features.csv")

    assert len(output) == 3000
    assert "UserName" not in output.columns
    assert "Email" not in output.columns


def test_brief_learner_features_are_present():
    features = build_features(ROOT / "data" / "raw")
    required = {
        "enrolment_count",
        "average_courses_per_category",
        "average_spend",
        "enrollment_frequency",
        "preferred_category",
        "preferred_level",
        "average_course_rating",
        "category_diversity",
        "learning_depth_index",
    }
    assert required.issubset(features.columns)
