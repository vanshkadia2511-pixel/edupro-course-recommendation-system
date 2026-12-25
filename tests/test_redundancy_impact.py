from pathlib import Path

from src.features import build_features
from src.modeling import evaluate_redundancy_impact

ROOT = Path(__file__).resolve().parents[1]


def test_redundancy_comparison_returns_full_and_core_sets():
    features = build_features(ROOT / "data" / "raw")
    results = evaluate_redundancy_impact(features, k_values=range(2, 4))

    assert set(results["feature_set"]) == {
        "full",
        "core_without_redundant_activity",
    }
    assert set(results["k"]) == {2, 3}
