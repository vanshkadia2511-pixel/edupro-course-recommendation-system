from pathlib import Path

import pytest

from src.features import build_features
from src.modeling import (
    add_single_enrolment_labels,
    build_cluster_metadata,
    cluster_repeat_learners,
    evaluate_cluster_counts,
    prepare_repeat_learner_matrix,
    validate_with_hierarchical_clustering,
)

ROOT = Path(__file__).resolve().parents[1]


def test_repeat_learner_matrix_excludes_sparse_learners():
    features = build_features(ROOT / "data" / "raw")
    repeat, matrix = prepare_repeat_learner_matrix(features)

    assert len(repeat) == 1380
    assert matrix.shape[0] == 1380
    assert matrix.shape[1] == 24
    assert "advanced_share" not in features.columns


def test_three_cluster_model_returns_profiles_and_assignment_count():
    features = build_features(ROOT / "data" / "raw")
    assignments, profile = cluster_repeat_learners(features, k=3)

    assert len(assignments) == 1380
    assert assignments["UserID"].is_unique
    assert set(assignments["cluster"]).issubset({0, 1, 2})
    assert len(profile) == 3
    assert int(profile["learner_count"].sum()) == 1380

    labeled = add_single_enrolment_labels(features, assignments)
    assert "segment_status" in labeled.columns
    assert "confidence" not in labeled.columns
    assert set(labeled["segment_status"]) == {"repeat_assigned", "insufficient_history"}


def test_cluster_evaluation_validates_k_and_includes_extra_metrics():
    features = build_features(ROOT / "data" / "raw")
    with pytest.raises(ValueError, match="2 <= k < n_samples"):
        cluster_repeat_learners(features, k=1)

    eval_df = evaluate_cluster_counts(features, k_values=range(2, 4))
    assert {"calinski_harabasz", "davies_bouldin"}.issubset(eval_df.columns)


def test_hierarchical_validation_reports_three_cluster_silhouette():
    features = build_features(ROOT / "data" / "raw")
    result = validate_with_hierarchical_clustering(features, k=3)

    assert result.iloc[0]["method"] == "Agglomerative"
    assert int(result.iloc[0]["k"]) == 3
    assert 0.0 <= float(result.iloc[0]["silhouette"]) <= 1.0


def test_cluster_helpers_reject_duplicate_user_ids():
    features = build_features(ROOT / "data" / "raw")
    assignments, profile = cluster_repeat_learners(features, k=3)
    duplicated = assignments.iloc[[0, 0]].copy()

    with pytest.raises(ValueError, match="unique UserID"):
        build_cluster_metadata(features, duplicated, float(profile["silhouette"].iloc[0]))
    with pytest.raises(ValueError, match="unique UserID"):
        add_single_enrolment_labels(features, duplicated)
