from pathlib import Path

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _ordered_candidates(
    history: list[str],
    courses: pd.DataFrame,
    popularity: pd.Series,
    seen_courses: set[str] | None = None,
) -> pd.DataFrame:
    category_by_course = courses.set_index("CourseID")["CourseCategory"]
    history_categories = category_by_course.reindex(history).dropna()
    category_counts = history_categories.value_counts()
    seen = set(history) if seen_courses is None else seen_courses

    candidates = courses.loc[~courses["CourseID"].isin(seen)].copy()
    candidates["category_preference"] = candidates["CourseCategory"].map(category_counts).fillna(0)
    candidates["popularity"] = candidates["CourseID"].map(popularity).fillna(0)
    max_popularity = candidates["popularity"].max()
    candidates["popularity_score"] = (
        candidates["popularity"] / max_popularity if max_popularity > 0 else 0
    )
    candidates["relevance_score"] = (
        candidates["category_preference"].mul(2)
        + candidates["popularity_score"]
        + candidates["CourseRating"].fillna(0).mul(0.2)
    )
    candidates = candidates.sort_values(
        ["relevance_score", "category_preference", "popularity", "CourseRating", "CourseID"],
        ascending=[False, False, False, False, True],
        kind="stable",
    )
    return candidates


def recommend_for_user(
    user_id: str,
    transactions: pd.DataFrame,
    courses: pd.DataFrame,
    limit: int = 5,
    cluster_assignments: pd.DataFrame | None = None,
    learner_profiles: pd.DataFrame | None = None,
    category_filter: str | None = None,
    level_filter: str | None = None,
) -> pd.DataFrame:
    """Recommend unseen courses; sparse histories use a low-confidence popularity fallback."""
    normalized_transactions = transactions.copy()
    normalized_transactions["UserID"] = normalized_transactions["UserID"].astype(str)
    normalized_transactions["CourseID"] = normalized_transactions["CourseID"].astype(str)
    courses = courses.copy()
    courses["CourseID"] = courses["CourseID"].astype(str)

    user_history = normalized_transactions.loc[
        normalized_transactions["UserID"].eq(str(user_id))
    ].copy()
    if "TransactionDate" in user_history:
        user_history["TransactionDate"] = pd.to_datetime(
            user_history["TransactionDate"], dayfirst=True, errors="coerce"
        )
        user_history = user_history.sort_values(
            ["TransactionDate", "TransactionID"], kind="stable"
        )

    history = user_history["CourseID"].astype(str).tolist()
    popularity = normalized_transactions["CourseID"].astype(str).value_counts()
    if cluster_assignments is not None:
        cluster_assignments = cluster_assignments.copy()
        cluster_assignments["UserID"] = cluster_assignments["UserID"].astype(str)
        user_cluster_row = cluster_assignments.loc[
            cluster_assignments["UserID"].eq(str(user_id))
        ]
        if not user_cluster_row.empty:
            cluster = int(user_cluster_row.iloc[0]["cluster"])
            if cluster >= 0:
                learner_ids = cluster_assignments.loc[
                    cluster_assignments["cluster"].eq(cluster), "UserID"
                ]
                cluster_transactions = normalized_transactions.loc[
                    normalized_transactions["UserID"].isin(learner_ids)
                ]
                if not cluster_transactions.empty:
                    popularity = cluster_transactions["CourseID"].value_counts()
    sparse_history = len(history) < 2
    ranking_history = [] if sparse_history else history
    candidates = _ordered_candidates(
        ranking_history, courses, popularity, seen_courses=set(history)
    )

    if learner_profiles is not None:
        profiles = learner_profiles.copy()
        profiles["UserID"] = profiles["UserID"].astype(str)
        target_profile = profiles.loc[profiles["UserID"].eq(str(user_id))]
        if not target_profile.empty:
            numeric_columns = profiles.select_dtypes(include="number").columns
            numeric_profiles = profiles[numeric_columns].fillna(0)
            scaled_profiles = StandardScaler().fit_transform(numeric_profiles)
            target_index = profiles.index.get_loc(target_profile.index[0])
            similarities = cosine_similarity(
                scaled_profiles[target_index:target_index + 1],
                scaled_profiles,
            )[0]
            similarity_order = sorted(
                range(len(profiles)),
                key=lambda index: (-similarities[index], str(profiles.iloc[index]["UserID"])),
            )
            similar_ids = [
                str(profiles.iloc[index]["UserID"])
                for index in similarity_order
                if str(profiles.iloc[index]["UserID"]) != str(user_id)
            ][:20]
            similar_history = normalized_transactions.loc[
                normalized_transactions["UserID"].isin(similar_ids)
            ]
            similar_popularity = similar_history["CourseID"].value_counts()
            candidates["similar_learner_score"] = (
                candidates["CourseID"].map(similar_popularity).fillna(0)
            )
            candidates["relevance_score"] = (
                candidates["relevance_score"]
                + candidates["similar_learner_score"].mul(0.1)
            )
            candidates = candidates.sort_values(
                ["relevance_score", "popularity", "CourseRating", "CourseID"],
                ascending=[False, False, False, True],
                kind="stable",
            )

    if category_filter:
        candidates = candidates.loc[
            candidates["CourseCategory"].eq(category_filter)
        ]
    if level_filter:
        candidates = candidates.loc[
            candidates["CourseID"].isin(
                courses.loc[courses["CourseLevel"].eq(level_filter), "CourseID"]
            )
        ]
    candidates = candidates.head(limit).copy()
    candidates["confidence"] = "Low" if sparse_history else "Provisional"
    candidates["recommendation_basis"] = (
        "Popularity fallback" if sparse_history else "Course-category history and popularity"
    )
    return candidates[
        ["CourseID", "CourseName", "CourseCategory", "confidence", "recommendation_basis"]
    ].reset_index(drop=True)


def evaluate_recommender(
    transactions: pd.DataFrame,
    courses: pd.DataFrame,
    cutoffs: tuple[int, ...] = (5, 10),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare category personalization with popularity using chronological holdouts."""
    events = transactions.copy()
    events["TransactionDate"] = pd.to_datetime(
        events["TransactionDate"], dayfirst=True, errors="coerce"
    )
    events = events.dropna(subset=["TransactionDate"])
    events["CourseID"] = events["CourseID"].astype(str)
    course_catalog = courses.copy()
    course_catalog["CourseID"] = course_catalog["CourseID"].astype(str)
    events = events.sort_values(
        ["TransactionDate", "TransactionID"], kind="stable"
    )

    rows = []
    popularity_by_date: dict[pd.Timestamp, pd.Series] = {}
    for user_id, user_events in events.groupby("UserID", sort=False):
        if len(user_events) < 3:
            continue

        target = user_events.iloc[-1]
        target_date = target["TransactionDate"]
        history_events = user_events.loc[user_events["TransactionDate"] < target_date]
        if len(history_events) < 2:
            continue

        if target_date not in popularity_by_date:
            earlier_events = events.loc[events["TransactionDate"] < target_date]
            popularity_by_date[target_date] = earlier_events["CourseID"].value_counts()

        history = history_events["CourseID"].tolist()
        popularity = popularity_by_date[target_date]
        seen_courses = set(history)
        popular = _ordered_candidates(
            [], course_catalog, popularity, seen_courses=seen_courses
        )
        personalized = _ordered_candidates(
            history, course_catalog, popularity, seen_courses=seen_courses
        )
        rows.append(
            {
                "UserID": user_id,
                "target_course": target["CourseID"],
                "target_category": str(
                    course_catalog.loc[
                        course_catalog["CourseID"].eq(target["CourseID"]),
                        "CourseCategory",
                    ].iloc[0]
                    if not course_catalog.loc[
                        course_catalog["CourseID"].eq(target["CourseID"])
                    ].empty
                    else ""
                ),
                "target_date": target_date.date().isoformat(),
                "training_enrolments": len(history),
                "popularity_top_10": popular["CourseID"].head(10).tolist(),
                "personalized_top_10": personalized["CourseID"].head(10).tolist(),
            }
        )

    predictions = pd.DataFrame(rows)
    metric_rows = []
    if not predictions.empty:
        for model_name, column in (
            ("Popularity", "popularity_top_10"),
            ("Category-personalized", "personalized_top_10"),
        ):
            for cutoff in cutoffs:
                reciprocal_ranks = []
                hits = []
                precisions = []
                category_match_rates = []
                for row in predictions.itertuples(index=False):
                    ranked = getattr(row, column)[:cutoff]
                    try:
                        rank = ranked.index(row.target_course) + 1
                    except ValueError:
                        rank = 0
                    hit = float(rank > 0)
                    hits.append(hit)
                    precisions.append(hit / cutoff)
                    reciprocal_ranks.append(1 / rank if rank else 0.0)
                    ranked_categories = course_catalog.set_index("CourseID").reindex(
                        ranked
                    )["CourseCategory"]
                    category_match_rates.append(
                        float(
                            ranked_categories
                            .eq(row.target_category)
                            .mean()
                            if len(ranked_categories)
                            else 0.0
                        )
                    )
                metric_rows.append(
                    {
                        "model": model_name,
                        "cutoff": cutoff,
                        "users_evaluated": len(predictions),
                        "hit_rate": sum(hits) / len(hits),
                        "precision_at_k": sum(precisions) / len(precisions),
                        "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks),
                        "category_match_lift_proxy": sum(category_match_rates)
                        / len(category_match_rates),
                    }
                )

    return pd.DataFrame(metric_rows), predictions


def main() -> None:
    transactions = pd.read_csv(RAW / "Transactions.csv")
    courses = pd.read_csv(RAW / "Courses.csv")
    metrics, predictions = evaluate_recommender(transactions, courses)

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(report_dir / "recommender_holdout_predictions.csv", index=False)
    metrics.to_csv(report_dir / "recommender_evaluation.csv", index=False)

    report = [
        "EduPro chronological recommender evaluation",
        "",
        "Protocol: hold out each eligible learner's latest enrolment; use only events",
        "strictly before its date for both learner history and global popularity.",
        "Eligibility: at least three total enrolments and at least two on earlier dates.",
        "Candidates already taken by that learner are excluded.",
        "Confidence labels are descriptive, not calibrated probabilities.",
        "",
        metrics.to_string(index=False) if not metrics.empty else "No eligible holdouts.",
    ]
    (report_dir / "recommender_evaluation.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print("\n".join(report))


if __name__ == "__main__":
    main()