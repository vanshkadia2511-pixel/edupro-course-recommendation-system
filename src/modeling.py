from pathlib import Path
import sys

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cluster_repeat_learners(features: pd.DataFrame, k: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    repeat = features.loc[features["enrolment_count"] >= 2].copy()
    repeat["Gender"] = repeat["Gender"].astype("category")

    numeric = repeat.select_dtypes(include="number").drop(columns=["enrolment_count"])
    numeric["Age"] = repeat["Age"]
    numeric["enrolment_count"] = repeat["enrolment_count"]

    scaler = StandardScaler()
    matrix = scaler.fit_transform(numeric.fillna(0))
    model = KMeans(n_clusters=k, random_state=SEED, n_init=20)
    repeat["cluster"] = model.fit_predict(matrix)

    repeat_profile = repeat.groupby("cluster").agg(
        learner_count=("UserID", "size"),
        mean_age=("Age", "mean"),
        mean_enrolments=("enrolment_count", "mean"),
        mean_spend=("total_spend", "mean"),
    ).round(2)

    repeat_profile["silhouette"] = round(silhouette_score(matrix, repeat["cluster"]), 3)
    return repeat[["UserID", "cluster"]], repeat_profile.reset_index()


def add_single_enrolment_labels(features: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    assignments = features[["UserID"]].merge(clusters, on="UserID", how="left")
    assignments["cluster"] = assignments["cluster"].fillna(-1).astype(int)
    assignments["confidence"] = assignments["cluster"].where(assignments["cluster"] >= 0, -1)
    return assignments


if __name__ == "__main__":
    from src.features import build_features

    features = build_features()
    cluster_assignments, profile = cluster_repeat_learners(features)
    assignments = add_single_enrolment_labels(features, cluster_assignments)

    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(processed / "learner_clusters.csv", index=False)
    profile.to_csv(ROOT / "reports" / "cluster_profile.csv", index=False)
    print(f"Saved: data/processed/learner_clusters.csv")
    print(profile.to_string(index=False))
