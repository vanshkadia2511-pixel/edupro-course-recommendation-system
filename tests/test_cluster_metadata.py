from pathlib import Path

from src.features import build_features
from src.modeling import (
    build_cluster_metadata,
    cluster_repeat_learners,
)

ROOT = Path(__file__).resolve().parents[1]


def test_cluster_metadata_covers_all_repeat_learners():
    features = build_features(ROOT / "data" / "raw")
    assignments, profile = cluster_repeat_learners(features, k=3)
    silhouette = float(profile["silhouette"].iloc[0])
    metadata = build_cluster_metadata(features, assignments, silhouette)

    assert len(metadata) == 3
    assert int(metadata["learner_count"].sum()) == 1380
    assert metadata["learner_percentage"].sum() == 100.0
    assert set(metadata["profile_type"]) == {"learned_repeat_learner_segment"}
    assert set(metadata["revenue_tier_source"]) == {"not_used"}


def test_cluster_metadata_has_distinguishing_numeric_fields():
    features = build_features(ROOT / "data" / "raw")
    assignments, profile = cluster_repeat_learners(features, k=3)
    metadata = build_cluster_metadata(
        features,
        assignments,
        float(profile["silhouette"].iloc[0]),
    )

    required = {
        "learner_count",
        "mean_enrolments",
        "median_enrolments",
        "mean_spend",
        "median_spend",
        "silhouette",
    }
    assert required.issubset(metadata.columns)
