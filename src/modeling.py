import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REDUNDANT_ACTIVITY_COLUMNS = [
    "distinct_courses",
    "category_diversity",
    "average_courses_per_category",
]
DUPLICATE_FEATURE_COLUMNS = ["advanced_share", "learning_depth_ratio"]


def _validate_k(k: int, n_samples: int) -> None:
    if k < 2 or k >= n_samples:
        raise ValueError(
            f"k must satisfy 2 <= k < n_samples ({n_samples}), got {k}"
        )


def prepare_repeat_learner_matrix(
    features: pd.DataFrame,
    exclude_redundant_activity: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    repeat = features.loc[features["enrolment_count"] >= 2].copy()
    if repeat.empty:
        raise ValueError("No repeat learners available for clustering.")

    numeric = repeat.select_dtypes(include="number").drop(
        columns=DUPLICATE_FEATURE_COLUMNS,
        errors="ignore",
    )
    if exclude_redundant_activity:
        numeric = numeric.drop(
            columns=REDUNDANT_ACTIVITY_COLUMNS,
            errors="ignore",
        )
    matrix = StandardScaler().fit_transform(numeric.fillna(0))
    return repeat, matrix


def cluster_repeat_learners(
    features: pd.DataFrame,
    k: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    repeat, matrix = prepare_repeat_learner_matrix(features)
    _validate_k(k, len(repeat))

    model = KMeans(n_clusters=k, random_state=SEED, n_init=20)
    repeat["cluster"] = model.fit_predict(matrix)

    repeat_profile = (
        repeat.groupby("cluster")
        .agg(
            learner_count=("UserID", "size"),
            mean_age=("Age", "mean"),
            mean_enrolments=("enrolment_count", "mean"),
            mean_spend=("total_spend", "mean"),
        )
        .round(2)
    )
    repeat_profile["silhouette"] = round(
        silhouette_score(matrix, repeat["cluster"]), 3
    )
    return repeat[["UserID", "cluster"]], repeat_profile.reset_index()


def build_cluster_metadata(
    features: pd.DataFrame,
    assignments: pd.DataFrame,
    silhouette: float,
) -> pd.DataFrame:
    """Build evidence-based cluster metadata without assigning personality labels."""
    if assignments["UserID"].duplicated().any():
        raise ValueError("assignments must have unique UserID values.")
    repeat = features.loc[features["enrolment_count"] >= 2].copy()
    enrolled = repeat.merge(assignments, on="UserID", how="inner")
    total_learners = len(enrolled)
    cluster_ids = sorted(enrolled["cluster"].unique())
    counts = np.array(
        [int(enrolled["cluster"].eq(cluster).sum()) for cluster in cluster_ids],
        dtype=int,
    )
    if total_learners > 0:
        scaled = counts / total_learners * 10000.0
        floors = np.floor(scaled).astype(int)
        remainder = 10000 - int(floors.sum())
        if remainder > 0:
            order = np.argsort(-(scaled - floors), kind="stable")
            floors[order[:remainder]] += 1
        percentages = floors / 100.0
    else:
        percentages = np.zeros(len(cluster_ids), dtype=float)

    rows = []
    for cluster, count, pct in zip(cluster_ids, counts, percentages):
        cluster_rows = enrolled.loc[enrolled["cluster"].eq(cluster)]
        rows.append(
            {
                "cluster": int(cluster),
                "learner_count": int(count),
                "learner_percentage": float(pct),
                "mean_age": round(float(cluster_rows["Age"].mean()), 2),
                "median_enrolments": round(
                    float(cluster_rows["enrolment_count"].median()), 2
                ),
                "mean_enrolments": round(
                    float(cluster_rows["enrolment_count"].mean()), 2
                ),
                "median_spend": round(
                    float(cluster_rows["total_spend"].median()), 2
                ),
                "mean_spend": round(float(cluster_rows["total_spend"].mean()), 2),
                "silhouette": round(float(silhouette), 3),
                "profile_type": "learned_repeat_learner_segment",
                "revenue_tier_source": "not_used",
            }
        )

    return pd.DataFrame(rows)


def evaluate_cluster_counts(
    features: pd.DataFrame,
    k_values: range = range(2, 7),
) -> pd.DataFrame:
    _, matrix = prepare_repeat_learner_matrix(features)

    rows = []
    for k in k_values:
        _validate_k(k, len(matrix))
        model = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        labels = model.fit_predict(matrix)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(matrix, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
                "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
            }
        )
    return pd.DataFrame(rows)


def validate_with_hierarchical_clustering(
    features: pd.DataFrame,
    k: int = 3,
) -> pd.DataFrame:
    _, matrix = prepare_repeat_learner_matrix(features)
    _validate_k(k, len(matrix))
    labels = AgglomerativeClustering(n_clusters=k).fit_predict(matrix)
    return pd.DataFrame(
        [
            {
                "method": "Agglomerative",
                "k": k,
                "silhouette": float(silhouette_score(matrix, labels)),
            }
        ]
    )


def evaluate_clustering_alternatives(
    features: pd.DataFrame,
    k_values: range = range(2, 7),
) -> pd.DataFrame:
    """Compare interpretable alternatives on the repeat-learner feature matrix."""
    _, matrix = prepare_repeat_learner_matrix(features)
    rows = []

    for k in k_values:
        _validate_k(k, len(matrix))
        kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        kmeans_labels = kmeans.fit_predict(matrix)
        rows.append(
            {
                "method": "KMeans",
                "parameter": f"k={k}",
                "clusters": k,
                "silhouette": float(silhouette_score(matrix, kmeans_labels)),
                "noise_points": 0,
            }
        )

        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=SEED,
            n_init=5,
        )
        gmm_labels = gmm.fit_predict(matrix)
        rows.append(
            {
                "method": "GaussianMixture",
                "parameter": f"k={k}",
                "clusters": k,
                "silhouette": float(silhouette_score(matrix, gmm_labels)),
                "noise_points": 0,
            }
        )

        hierarchical = AgglomerativeClustering(n_clusters=k)
        hierarchical_labels = hierarchical.fit_predict(matrix)
        rows.append(
            {
                "method": "Agglomerative",
                "parameter": f"k={k}",
                "clusters": k,
                "silhouette": float(silhouette_score(matrix, hierarchical_labels)),
                "noise_points": 0,
            }
        )

    for eps in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        dbscan = DBSCAN(eps=eps, min_samples=5)
        dbscan_labels = dbscan.fit_predict(matrix)
        cluster_count = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
        noise_count = int((dbscan_labels == -1).sum())
        dbscan_silhouette = (
            float(silhouette_score(matrix, dbscan_labels))
            if 1 < cluster_count < len(dbscan_labels)
            else float("nan")
        )
        rows.append(
            {
                "method": "DBSCAN",
                "parameter": f"eps={eps}",
                "clusters": cluster_count,
                "silhouette": dbscan_silhouette,
                "noise_points": noise_count,
            }
        )

    return pd.DataFrame(rows)


def evaluate_kmeans_stability(
    features: pd.DataFrame,
    k_values: range = range(2, 7),
    seeds: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030),
) -> pd.DataFrame:
    """Measure all-pairwise repeat-run agreement for K-means using adjusted Rand index."""
    if len(seeds) < 2:
        raise ValueError("At least two seeds are required to evaluate stability.")
    _, matrix = prepare_repeat_learner_matrix(features)
    rows = []

    for k in k_values:
        _validate_k(k, len(matrix))
        labels_by_seed = [
            KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(matrix)
            for seed in seeds
        ]
        pair_scores = [
            adjusted_rand_score(labels_a, labels_b)
            for labels_a, labels_b in combinations(labels_by_seed, 2)
        ]
        rows.append(
            {
                "k": k,
                "pairs_compared": len(pair_scores),
                "mean_adjusted_rand": float(np.mean(pair_scores)),
                "minimum_adjusted_rand": float(np.min(pair_scores)),
            }
        )

    return pd.DataFrame(rows)


def evaluate_redundancy_impact(
    features: pd.DataFrame,
    k_values: range = range(2, 7),
) -> pd.DataFrame:
    """Compare full and reduced repeat-learner feature matrices without refitting full KMeans."""
    _, full_matrix = prepare_repeat_learner_matrix(
        features, exclude_redundant_activity=False
    )
    _, core_matrix = prepare_repeat_learner_matrix(
        features, exclude_redundant_activity=True
    )

    rows = []
    full_labels_by_k: dict[int, np.ndarray] = {}
    for k in k_values:
        _validate_k(k, len(full_matrix))
        full_labels = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(
            full_matrix
        )
        full_labels_by_k[k] = full_labels
        rows.append(
            {
                "feature_set": "full",
                "k": k,
                "silhouette": float(silhouette_score(full_matrix, full_labels)),
                "adjusted_rand_vs_full": 1.0,
            }
        )

    for k in k_values:
        core_labels = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(
            core_matrix
        )
        rows.append(
            {
                "feature_set": "core_without_redundant_activity",
                "k": k,
                "silhouette": float(silhouette_score(core_matrix, core_labels)),
                "adjusted_rand_vs_full": float(
                    adjusted_rand_score(full_labels_by_k[k], core_labels)
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_intra_cluster_similarity(
    features: pd.DataFrame,
    k: int = 3,
) -> pd.DataFrame:
    _, matrix = prepare_repeat_learner_matrix(features)
    _validate_k(k, len(matrix))
    labels = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(matrix)

    rows = []
    for cluster in sorted(set(labels)):
        cluster_matrix = matrix[labels == cluster]
        centroid = cluster_matrix.mean(axis=0).reshape(1, -1)
        similarity = cosine_similarity(cluster_matrix, centroid).mean()
        rows.append(
            {
                "cluster": int(cluster),
                "learner_count": len(cluster_matrix),
                "mean_cosine_similarity": round(float(similarity), 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_categorical_encoding_impact(
    features: pd.DataFrame,
    k_values: range = range(2, 7),
) -> pd.DataFrame:
    """Compare core numeric matrix vs. adding one-hot encoded Gender."""
    repeat, core_matrix = prepare_repeat_learner_matrix(
        features, exclude_redundant_activity=True
    )
    numeric = repeat.select_dtypes(include="number").drop(
        columns=DUPLICATE_FEATURE_COLUMNS + REDUNDANT_ACTIVITY_COLUMNS,
        errors="ignore",
    )
    gender_encoded = pd.get_dummies(
        repeat["Gender"].fillna("Unknown").astype(str),
        prefix="gender",
        dtype=float,
    )
    encoded_frame = pd.concat([numeric.fillna(0), gender_encoded], axis=1)
    encoded_matrix = StandardScaler().fit_transform(encoded_frame)

    rows = []
    for k in k_values:
        _validate_k(k, len(core_matrix))
        core_labels = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(
            core_matrix
        )
        enc_labels = KMeans(n_clusters=k, random_state=SEED, n_init=20).fit_predict(
            encoded_matrix
        )
        rows.append(
            {
                "k": k,
                "core_24_silhouette": float(silhouette_score(core_matrix, core_labels)),
                "with_gender_encoded_silhouette": float(
                    silhouette_score(encoded_matrix, enc_labels)
                ),
                "adjusted_rand_vs_core": float(
                    adjusted_rand_score(core_labels, enc_labels)
                ),
            }
        )
    return pd.DataFrame(rows)


def build_segment_comparison_summary(
    features: pd.DataFrame,
    assignments: pd.DataFrame,
    intra_similarity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build rich side-by-side segment comparison table for dashboard panels."""
    repeat = features.loc[features["enrolment_count"] >= 2].copy()
    merged = repeat.merge(
        assignments[["UserID", "cluster"]].drop_duplicates(subset="UserID"),
        on="UserID",
        how="inner",
    )
    merged = merged.loc[merged["cluster"] >= 0].copy()
    cat_cols = [c for c in merged.columns if c.startswith("category_share_")]
    sim_map: dict[int, float] = {}
    if intra_similarity is not None and not intra_similarity.empty:
        sim_map = dict(
            zip(
                intra_similarity["cluster"].astype(int),
                intra_similarity["mean_cosine_similarity"].astype(float),
            )
        )

    rows = []
    total = len(merged)
    for cluster in sorted(merged["cluster"].unique()):
        sub = merged.loc[merged["cluster"].eq(cluster)]
        top_cats = ""
        if cat_cols:
            means = sub[cat_cols].mean().sort_values(ascending=False)
            top_cats = ", ".join(
                f"{name.replace('category_share_', '')} ({val * 100:.1f}%)"
                for name, val in means.head(3).items()
            )
        rows.append(
            {
                "cluster": int(cluster),
                "learner_count": len(sub),
                "learner_share_pct": round(len(sub) / total * 100, 2) if total else 0.0,
                "mean_age": round(float(sub["Age"].mean()), 2),
                "median_enrolments": round(float(sub["enrolment_count"].median()), 2),
                "mean_enrolments": round(float(sub["enrolment_count"].mean()), 2),
                "median_spend": round(float(sub["total_spend"].median()), 2),
                "mean_spend": round(float(sub["total_spend"].mean()), 2),
                "paid_share_pct": round(float(sub["paid_share"].mean()) * 100, 1),
                "mean_rating": round(float(sub["average_course_rating"].mean()), 2),
                "beginner_share_pct": round(
                    float(sub.get("level_share_Beginner", pd.Series([0.0])).mean()) * 100,
                    1,
                ),
                "intermediate_share_pct": round(
                    float(sub.get("level_share_Intermediate", pd.Series([0.0])).mean()) * 100,
                    1,
                ),
                "advanced_share_pct": round(
                    float(sub.get("level_share_Advanced", pd.Series([0.0])).mean()) * 100,
                    1,
                ),
                "mean_depth_ratio": round(
                    float(sub.get("learning_depth_ratio", pd.Series([0.0])).mean()),
                    3,
                ),
                "intra_cluster_cosine_sim": sim_map.get(int(cluster), float("nan")),
                "top_categories": top_cats,
            }
        )
    return pd.DataFrame(rows)


def save_elbow_silhouette_figure(
    cluster_evaluation: pd.DataFrame,
    output_path: Path,
    selected_k: int = 3,
) -> Path:
    """Save dual-panel Elbow (inertia) and Silhouette score figure across k."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ks = cluster_evaluation["k"].tolist()

    axes[0].plot(ks, cluster_evaluation["inertia"], marker="o", color="#1b5e20", linewidth=2)
    if selected_k in ks:
        sel = cluster_evaluation.loc[cluster_evaluation["k"].eq(selected_k)].iloc[0]
        axes[0].scatter([selected_k], [sel["inertia"]], color="#d84315", s=90, zorder=5, label=f"Selected k={selected_k}")
        axes[0].legend(loc="upper right")
    axes[0].set_title("Elbow Method (K-Means Inertia)")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (lower = tighter)")
    axes[0].set_xticks(ks)
    axes[0].grid(alpha=0.25)

    axes[1].plot(ks, cluster_evaluation["silhouette"], marker="s", color="#1565c0", linewidth=2)
    if selected_k in ks:
        sel = cluster_evaluation.loc[cluster_evaluation["k"].eq(selected_k)].iloc[0]
        axes[1].scatter([selected_k], [sel["silhouette"]], color="#d84315", s=90, zorder=5, label=f"k={selected_k} ({sel['silhouette']:.3f})")
        axes[1].legend(loc="upper left")
    axes[1].set_title("Silhouette Score (24 Core Features)")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Mean silhouette (-1 to 1)")
    axes[1].set_xticks(ks)
    axes[1].set_ylim(0, max(0.25, float(cluster_evaluation["silhouette"].max()) * 1.25))
    axes[1].grid(alpha=0.25)

    fig.suptitle("Repeat-Learner Cluster Selection Validation (n = 1,380, seed = 2026)", fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def add_single_enrolment_labels(
    features: pd.DataFrame,
    clusters: pd.DataFrame,
) -> pd.DataFrame:
    if clusters["UserID"].duplicated().any():
        raise ValueError("clusters must have unique UserID values.")
    assignments = features[["UserID"]].merge(clusters, on="UserID", how="left")
    assignments["cluster"] = assignments["cluster"].fillna(-1).astype(int)
    assignments["segment_status"] = np.where(
        assignments["cluster"] >= 0,
        "repeat_assigned",
        "insufficient_history",
    )
    return assignments


if __name__ == "__main__":
    from src.features import build_features

    features = build_features()
    cluster_assignments, profile = cluster_repeat_learners(features)
    assignments = add_single_enrolment_labels(features, cluster_assignments)
    cluster_silhouette = (
        float(profile["silhouette"].iloc[0]) if not profile.empty else 0.0
    )
    cluster_metadata = build_cluster_metadata(
        features, cluster_assignments, cluster_silhouette
    )
    cluster_evaluation = evaluate_cluster_counts(features)
    hierarchical_evaluation = validate_with_hierarchical_clustering(features)
    alternative_evaluation = evaluate_clustering_alternatives(features)
    kmeans_stability = evaluate_kmeans_stability(features)
    redundancy_evaluation = evaluate_redundancy_impact(features)
    encoding_evaluation = evaluate_categorical_encoding_impact(features)
    intra_similarity = calculate_intra_cluster_similarity(features)
    segment_comparison = build_segment_comparison_summary(
        features, assignments, intra_similarity
    )

    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(processed / "learner_clusters.csv", index=False)
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    profile.to_csv(reports / "cluster_profile.csv", index=False)
    cluster_metadata.to_csv(reports / "cluster_metadata.csv", index=False)
    cluster_evaluation.to_csv(reports / "cluster_evaluation.csv", index=False)
    hierarchical_evaluation.to_csv(
        reports / "hierarchical_validation.csv", index=False
    )
    alternative_evaluation.to_csv(
        reports / "clustering_alternatives.csv", index=False
    )
    kmeans_stability.to_csv(reports / "kmeans_stability.csv", index=False)
    redundancy_evaluation.to_csv(
        reports / "clustering_redundancy_impact.csv", index=False
    )
    encoding_evaluation.to_csv(
        reports / "clustering_encoding_impact.csv", index=False
    )
    intra_similarity.to_csv(reports / "intra_cluster_similarity.csv", index=False)
    segment_comparison.to_csv(reports / "segment_comparison.csv", index=False)
    save_elbow_silhouette_figure(
        cluster_evaluation, reports / "figures" / "08_elbow_and_silhouette.png"
    )
    print("Saved: data/processed/learner_clusters.csv")
    print("Saved: reports/figures/08_elbow_and_silhouette.png")
    print(profile.to_string(index=False))
