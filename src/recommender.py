from pathlib import Path

import pandas as pd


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
    candidates = candidates.sort_values(
        ["category_preference", "popularity", "CourseRating", "CourseID"],
        ascending=[False, False, False, True],
        kind="stable",
    )
    return candidates


def recommend_for_user(
    user_id: str,
    transactions: pd.DataFrame,
    courses: pd.DataFrame,
    limit: int = 5,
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
    popularity = transactions["CourseID"].astype(str).value_counts()
    sparse_history = len(history) < 2
    ranking_history = [] if sparse_history else history
    candidates = _ordered_candidates(
        ranking_history, courses, popularity, seen_courses=set(history)
    ).head(limit).copy()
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
                for row in predictions.itertuples(index=False):
                    ranked = getattr(row, column)[:cutoff]
                    try:
                        rank = ranked.index(row.target_course) + 1
                    except ValueError:
                        rank = 0
                    hits.append(float(rank > 0))
                    reciprocal_ranks.append(1 / rank if rank else 0.0)
                metric_rows.append(
                    {
                        "model": model_name,
                        "cutoff": cutoff,
                        "users_evaluated": len(predictions),
                        "hit_rate": sum(hits) / len(hits),
                        "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks),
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