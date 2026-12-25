from pathlib import Path

from src.features import build_features
from src.modeling import (
    evaluate_clustering_alternatives,
    evaluate_kmeans_stability,
)

ROOT = Path(__file__).resolve().parents[1]


def test_clustering_alternatives_include_all_methods():
    features = build_features(ROOT / "data" / "raw")
    results = evaluate_clustering_alternatives(features, k_values=range(2, 4))

    assert set(results["method"]) == {
        "KMeans",
        "GaussianMixture",
        "Agglomerative",
        "DBSCAN",
    }
    assert len(results) >= 12
    assert {"silhouette", "clusters", "noise_points"}.issubset(results.columns)


def test_kmeans_stability_reports_k_values():
    features = build_features(ROOT / "data" / "raw")
    results = evaluate_kmeans_stability(
        features,
        k_values=range(2, 5),
        seeds=(2026, 2027),
    )

    assert set(results["k"]) == {2, 3, 4}
    assert results["mean_adjusted_rand"].between(0.0, 1.0).all()
