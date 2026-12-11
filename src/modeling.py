from pathlib import Path
import sys

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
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


def evaluate_cluster_counts(features: pd.DataFrame, k_values: range = range(2, 7)) -> pd.DataFrame:
    repeat = features.loc[features["enrolment_count"] >= 2].copy()
    numeric = repeat.select_dtypes(include="number").drop(columns=["enrolment_count"])
    numeric["Age"] = repeat["Age"]
    numeric["enrolment_count"] = repeat["enrolment_count"]
    matrix = StandardScaler().fit_transform(numeric.fillna(0))

    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        labels = model.fit_predict(matrix)
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(matrix, labels),
            }
        )
    return pd.DataFrame(rows)


def validate_with_hierarchical_clustering(features: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    repeat = features.loc[features["enrolment_count"] >= 2].copy()
    numeric = repeat.select_dtypes(include="number").drop(columns=["enrolment_count"])
    numeric["Age"] = repeat["Age"]
    numeric["enrolment_count"] = repeat["enrolment_count"]
    matrix = StandardScaler().fit_transform(numeric.fillna(0))
    labels = AgglomerativeClustering(n_clusters=k).fit_predict(matrix)
    return pd.DataFrame(
        [
            {
                "method": "Agglomerative",
                "k": k,
                "silhouette": silhouette_score(matrix, labels),
            }
        ]
    )


def calculate_intra_cluster_similarity(features: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    repeat = features.loc[features["enrolment_count"] >= 2].copy()
    numeric = repeat.select_dtypes(include="number").drop(columns=["enrolment_count"])
    numeric["Age"] = repeat["Age"]
    numeric["enrolment_count"] = repeat["enrolment_count"]
    matrix = StandardScaler().fit_transform(numeric.fillna(0))
    labels = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(matrix)

    rows = []
    for cluster in sorted(set(labels)):
        cluster_matrix = matrix[labels == cluster]
        centroid = cluster_matrix.mean(axis=0).reshape(1, -1)
        similarity = cosine_similarity(cluster_matrix, centroid).mean()
        rows.append(
            {
                "cluster": cluster,
                "learner_count": len(cluster_matrix),
                "mean_cosine_similarity": round(float(similarity), 4),
            }
        )
    return pd.DataFrame(rows)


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
    cluster_evaluation = evaluate_cluster_counts(features)
    hierarchical_evaluation = validate_with_hierarchical_clustering(features)
    intra_similarity = calculate_intra_cluster_similarity(features)

    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(processed / "learner_clusters.csv", index=False)
    profile.to_csv(ROOT / "reports" / "cluster_profile.csv", index=False)
    cluster_evaluation.to_csv(ROOT / "reports" / "cluster_evaluation.csv", index=False)
    hierarchical_evaluation.to_csv(ROOT / "reports" / "hierarchical_validation.csv", index=False)
    intra_similarity.to_csv(ROOT / "reports" / "intra_cluster_similarity.csv", index=False)
    print(f"Saved: data/processed/learner_clusters.csv")
    print(profile.to_string(index=False))
