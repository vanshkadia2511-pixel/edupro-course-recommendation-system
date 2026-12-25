import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import parse_transaction_dates

RAW = ROOT / "data" / "raw"
NON_BEHAVIORAL_PROFILE_COLUMNS = {
    "UserID",
    "Age",
    "cluster",
    "confidence",
    "segment_status",
}


def _compute_content_similarity(
    history: list[str],
    course_catalog: pd.DataFrame,
) -> pd.Series:
    """Compute mean cosine similarity on course metadata (category, level, type)."""
    if not history or course_catalog.empty:
        return pd.Series(0.0, index=course_catalog["CourseID"], dtype=float)
    meta_cols = [
        col
        for col in ("CourseCategory", "CourseLevel", "CourseType")
        if col in course_catalog.columns
    ]
    if not meta_cols:
        return pd.Series(0.0, index=course_catalog["CourseID"], dtype=float)
    encoded = pd.get_dummies(
        course_catalog[meta_cols].fillna("Unknown").astype(str),
        dtype=float,
    )
    encoded.index = course_catalog["CourseID"].astype(str)
    valid_history = [cid for cid in history if cid in encoded.index]
    if not valid_history:
        return pd.Series(0.0, index=encoded.index, dtype=float)
    user_vec = encoded.loc[valid_history].mean(axis=0).to_numpy(dtype=float).reshape(1, -1)
    sims = cosine_similarity(encoded.to_numpy(dtype=float), user_vec).ravel()
    return pd.Series(sims, index=encoded.index, dtype=float)


def _detect_title_level_mismatch(course_name: str, course_level: str) -> str:
    """Return a concise warning when course title keywords conflict with CourseLevel."""
    lower = str(course_name).lower()
    level = str(course_level)
    if ("beginner" in lower or "beginners" in lower) and level != "Beginner":
        return f"Title mentions Beginner, metadata lists {level}"
    if "intermediate" in lower and level != "Intermediate":
        return f"Title mentions Intermediate, metadata lists {level}"
    if "advanced" in lower and level != "Advanced":
        return f"Title mentions Advanced, metadata lists {level}"
    return ""


def _ordered_candidates(
    history: list[str],
    courses: pd.DataFrame,
    popularity: pd.Series,
    seen_courses: set[str] | None = None,
    rating_weight: float = 0.0,
    use_content_similarity: bool = False,
) -> pd.DataFrame:
    course_catalog = courses.drop_duplicates(subset="CourseID")
    category_by_course = course_catalog.set_index("CourseID")["CourseCategory"]
    history_categories = category_by_course.reindex(history).dropna()
    category_counts = history_categories.value_counts()
    seen = set(history) if seen_courses is None else seen_courses

    candidates = course_catalog.loc[~course_catalog["CourseID"].isin(seen)].copy()
    candidates["category_preference"] = (
        pd.to_numeric(
            candidates["CourseCategory"].map(category_counts), errors="coerce"
        ).fillna(0.0)
    )
    candidates["popularity"] = (
        pd.to_numeric(candidates["CourseID"].map(popularity), errors="coerce").fillna(
            0.0
        )
    )
    max_popularity = candidates["popularity"].max() if not candidates.empty else 0.0
    candidates["popularity_score"] = (
        candidates["popularity"] / max_popularity if max_popularity > 0 else 0.0
    )
    if use_content_similarity and history:
        content_sims = _compute_content_similarity(history, course_catalog)
        candidates["content_score"] = (
            pd.to_numeric(
                candidates["CourseID"].map(content_sims), errors="coerce"
            ).fillna(0.0)
        )
    else:
        candidates["content_score"] = 0.0

    numeric_rating = (
        pd.to_numeric(candidates["CourseRating"], errors="coerce").fillna(0.0)
        if "CourseRating" in candidates.columns
        else pd.Series(0.0, index=candidates.index, dtype=float)
    )
    candidates["rating_score"] = (numeric_rating / 5.0).clip(lower=0.0, upper=1.0)
    candidates["similar_learner_score"] = 0.0

    candidates["relevance_score"] = (
        candidates["category_preference"].mul(2)
        + candidates["popularity_score"]
        + candidates["content_score"]
        + candidates["rating_score"].mul(rating_weight)
    )
    return candidates.sort_values(
        [
            "relevance_score",
            "category_preference",
            "popularity",
            "CourseRating",
            "CourseID",
        ],
        ascending=[False, False, False, False, True],
        kind="stable",
    )


def recommend_for_user(
    user_id: str,
    transactions: pd.DataFrame,
    courses: pd.DataFrame,
    limit: int = 5,
    cluster_assignments: pd.DataFrame | None = None,
    learner_profiles: pd.DataFrame | None = None,
    category_filter: str | None = None,
    level_filter: str | None = None,
    rating_weight: float = 0.0,
    use_content_similarity: bool = False,
    include_details: bool = False,
) -> pd.DataFrame:
    """Recommend unseen courses; sparse histories use a low-confidence popularity fallback."""
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if rating_weight < 0:
        raise ValueError("rating_weight must be non-negative")

    normalized_transactions = transactions.copy()
    normalized_transactions["UserID"] = normalized_transactions["UserID"].astype(str)
    normalized_transactions["CourseID"] = normalized_transactions["CourseID"].astype(str)
    course_catalog = courses.copy()
    course_catalog["CourseID"] = course_catalog["CourseID"].astype(str)
    course_catalog = course_catalog.drop_duplicates(subset="CourseID")

    user_history = normalized_transactions.loc[
        normalized_transactions["UserID"].eq(str(user_id))
    ].copy()
    if "TransactionDate" in user_history:
        user_history["TransactionDate"] = parse_transaction_dates(
            user_history["TransactionDate"]
        )
        sort_columns = ["TransactionDate"]
        if "TransactionID" in user_history:
            sort_columns.append("TransactionID")
        user_history = user_history.sort_values(sort_columns, kind="stable")

    history = user_history["CourseID"].astype(str).tolist()
    seen_courses = set(history)
    sparse_history = len(seen_courses) < 2

    popularity = normalized_transactions["CourseID"].astype(str).value_counts()
    used_cluster_popularity = False
    if cluster_assignments is not None and not sparse_history:
        assignments = cluster_assignments.copy()
        assignments["UserID"] = assignments["UserID"].astype(str)
        assignments = assignments.drop_duplicates(subset="UserID")
        user_cluster_row = assignments.loc[assignments["UserID"].eq(str(user_id))]
        if not user_cluster_row.empty:
            cluster_val = user_cluster_row.iloc[0]["cluster"]
            if pd.notna(cluster_val):
                cluster = int(cluster_val)
                if cluster >= 0:
                    learner_ids = assignments.loc[
                        assignments["cluster"].eq(cluster), "UserID"
                    ]
                    cluster_transactions = normalized_transactions.loc[
                        normalized_transactions["UserID"].isin(learner_ids)
                    ]
                    if not cluster_transactions.empty:
                        popularity = cluster_transactions["CourseID"].value_counts()
                        used_cluster_popularity = True

    ranking_history = [] if sparse_history else history
    candidates = _ordered_candidates(
        ranking_history,
        course_catalog,
        popularity,
        seen_courses=seen_courses,
        rating_weight=0.0 if sparse_history else rating_weight,
        use_content_similarity=False if sparse_history else use_content_similarity,
    )

    used_similar_learners = False
    if learner_profiles is not None and not sparse_history:
        profiles = learner_profiles.copy()
        profiles["UserID"] = profiles["UserID"].astype(str)
        profiles = profiles.drop_duplicates(subset="UserID").reset_index(drop=True)
        target_profile = profiles.loc[profiles["UserID"].eq(str(user_id))]
        if not target_profile.empty and len(profiles) >= 2:
            numeric_columns = [
                col
                for col in profiles.select_dtypes(include="number").columns
                if col not in NON_BEHAVIORAL_PROFILE_COLUMNS
            ]
            if numeric_columns:
                numeric_profiles = profiles[numeric_columns].fillna(0)
                scaled_profiles = StandardScaler().fit_transform(numeric_profiles)
                target_index = int(target_profile.index[0])
                similarities = cosine_similarity(
                    scaled_profiles[target_index : target_index + 1],
                    scaled_profiles,
                )[0]
                similarity_order = sorted(
                    range(len(profiles)),
                    key=lambda idx: (
                        -similarities[idx],
                        str(profiles.iloc[idx]["UserID"]),
                    ),
                )
                similar_ids = [
                    str(profiles.iloc[idx]["UserID"])
                    for idx in similarity_order
                    if str(profiles.iloc[idx]["UserID"]) != str(user_id)
                ][:20]
                similar_history = normalized_transactions.loc[
                    normalized_transactions["UserID"].isin(similar_ids)
                ]
                similar_popularity = similar_history["CourseID"].value_counts()
                raw_sim_score = pd.to_numeric(
                    candidates["CourseID"].map(similar_popularity), errors="coerce"
                ).fillna(0.0)
                max_sim_score = raw_sim_score.max() if not candidates.empty else 0.0
                if max_sim_score > 0:
                    candidates["similar_learner_score"] = raw_sim_score / max_sim_score
                    candidates["relevance_score"] = (
                        candidates["relevance_score"]
                        + candidates["similar_learner_score"].mul(0.1)
                    )
                    candidates = candidates.sort_values(
                        [
                            "relevance_score",
                            "category_preference",
                            "popularity",
                            "CourseRating",
                            "CourseID",
                        ],
                        ascending=[False, False, False, False, True],
                        kind="stable",
                    )
                    used_similar_learners = True

    if category_filter:
        candidates = candidates.loc[
            candidates["CourseCategory"].eq(category_filter)
        ]
    if level_filter and "CourseLevel" in candidates.columns:
        candidates = candidates.loc[candidates["CourseLevel"].eq(level_filter)]

    candidates = candidates.head(limit).copy()
    if sparse_history:
        candidates["confidence"] = "Low"
        candidates["recommendation_basis"] = "Popularity fallback"
    else:
        basis_parts = [
            "cluster popularity" if used_cluster_popularity else "popularity"
        ]
        if use_content_similarity:
            basis_parts.append("content similarity")
        if rating_weight > 0:
            basis_parts.append("rating weighting")
        if used_similar_learners:
            basis_parts.append("similar-learner signal")
        candidates["confidence"] = "Provisional"
        candidates["recommendation_basis"] = (
            "Course-category history and " + " and ".join(basis_parts)
        )

    base_columns = [
        "CourseID",
        "CourseName",
        "CourseCategory",
        "confidence",
        "recommendation_basis",
    ]
    if not include_details:
        return candidates[base_columns].reset_index(drop=True)

    reasons = []
    for row in candidates.itertuples(index=False):
        parts = []
        if sparse_history:
            parts.append("Popular across platform (cold-start fallback)")
        else:
            if float(row.category_preference) > 0:
                parts.append(f"Matches prior category ({int(row.category_preference)}x)")
            if use_content_similarity and float(row.content_score) > 0:
                parts.append(f"Content match {float(row.content_score):.2f}")
            pop_label = "Cluster popularity" if used_cluster_popularity else "Popularity"
            parts.append(f"{pop_label} {float(row.popularity_score):.2f}")
            if used_similar_learners and float(row.similar_learner_score) > 0:
                parts.append(f"Similar learners {float(row.similar_learner_score):.2f}")
            if rating_weight > 0:
                parts.append(f"Rating {float(row.rating_score) * 5.0:.2f}/5")
        reasons.append(" · ".join(parts))

    candidates["reason_text"] = reasons
    candidates["weighted_rating_term"] = (
        candidates["rating_score"].mul(0.0 if sparse_history else rating_weight)
    )
    candidates["rating_weight_used"] = 0.0 if sparse_history else float(rating_weight)
    candidates["metadata_warning"] = [
        _detect_title_level_mismatch(name, level)
        for name, level in zip(
            candidates["CourseName"],
            candidates["CourseLevel"] if "CourseLevel" in candidates.columns else [""] * len(candidates),
        )
    ]
    detail_columns = [
        col
        for col in (
            "CourseLevel",
            "CourseType",
            "CourseRating",
            "category_preference",
            "popularity_score",
            "content_score",
            "rating_score",
            "weighted_rating_term",
            "similar_learner_score",
            "relevance_score",
            "reason_text",
            "metadata_warning",
        )
        if col in candidates.columns
    ]
    return candidates[base_columns + detail_columns].reset_index(drop=True)


def build_learning_path(
    recommendations: pd.DataFrame,
    courses: pd.DataFrame,
) -> pd.DataFrame:
    """Organize recommended courses into a Beginner -> Intermediate -> Advanced path.

    Levels are catalogue metadata only, not validated prerequisite chains.
    """
    if recommendations.empty:
        return pd.DataFrame()
    stage_order = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
    stage_labels = {
        1: "Stage 1 — Foundation (Beginner)",
        2: "Stage 2 — Skill-Building (Intermediate)",
        3: "Stage 3 — Specialization (Advanced)",
    }
    path = recommendations.copy()
    if "CourseLevel" not in path.columns:
        lookup = courses.drop_duplicates(subset="CourseID")[["CourseID", "CourseLevel"]]
        path["CourseID"] = path["CourseID"].astype(str)
        lookup = lookup.copy()
        lookup["CourseID"] = lookup["CourseID"].astype(str)
        path = path.merge(lookup, on="CourseID", how="left")
    path["stage_number"] = path["CourseLevel"].map(stage_order).fillna(2).astype(int)
    path["stage_label"] = path["stage_number"].map(stage_labels)
    if "metadata_warning" not in path.columns:
        path["metadata_warning"] = [
            _detect_title_level_mismatch(name, level)
            for name, level in zip(path["CourseName"], path["CourseLevel"])
        ]
    path["original_rank"] = np.arange(1, len(path) + 1)
    sort_cols = ["stage_number", "original_rank"]
    return path.sort_values(sort_cols, kind="stable").reset_index(drop=True)


def evaluate_hybrid_strategies(
    transactions: pd.DataFrame,
    courses: pd.DataFrame,
    cluster_assignments: pd.DataFrame | None = None,
    learner_profiles: pd.DataFrame | None = None,
    cutoffs: tuple[int, ...] = (5, 10),
    rating_weight: float = 0.5,
) -> pd.DataFrame:
    """Compare leak-free baselines, rating/content hybrids, and descriptive cluster-aware mode."""
    events = transactions.copy()
    events["TransactionDate"] = parse_transaction_dates(events["TransactionDate"])
    events = events.dropna(subset=["TransactionDate"])
    events["UserID"] = events["UserID"].astype(str)
    events["CourseID"] = events["CourseID"].astype(str)
    course_catalog = courses.copy()
    course_catalog["CourseID"] = course_catalog["CourseID"].astype(str)
    course_catalog = course_catalog.drop_duplicates(subset="CourseID")
    sort_cols = ["TransactionDate"]
    if "TransactionID" in events.columns:
        sort_cols.append("TransactionID")
    events = events.sort_values(sort_cols, kind="stable")

    category_by_course = course_catalog.set_index("CourseID")["CourseCategory"]
    total_courses = len(course_catalog)
    max_cutoff = max(cutoffs)

    strategies: list[tuple[str, str]] = [
        ("Rating", "Leak-free baseline"),
        ("Popularity", "Leak-free baseline"),
        ("Category-personalized", "Leak-free baseline"),
        (f"Category + Rating ({rating_weight:.1f})", "Leak-free client hybrid"),
        (
            f"Content + Pop + Rating ({rating_weight:.1f})",
            "Leak-free client hybrid (cat+level+type cosine)",
        ),
    ]
    use_descriptive_hybrid = (
        cluster_assignments is not None or learner_profiles is not None
    )
    if use_descriptive_hybrid:
        strategies.append(
            (
                "Full Hybrid (Cluster + Content + Similar + Rating)",
                "Descriptive only: uses full-dataset clusters/profiles (not strictly leak-free)",
            )
        )

    pre_cluster_tx: dict[tuple[pd.Timestamp, int], pd.Series] = {}
    cluster_map: dict[str, int] = {}
    if cluster_assignments is not None and not cluster_assignments.empty:
        ca = cluster_assignments.drop_duplicates(subset="UserID").copy()
        ca["UserID"] = ca["UserID"].astype(str)
        cluster_map = dict(zip(ca["UserID"], ca["cluster"].fillna(-1).astype(int)))

    similar_users_map: dict[str, list[str]] = {}
    if learner_profiles is not None and not learner_profiles.empty:
        profiles = learner_profiles.drop_duplicates(subset="UserID").reset_index(drop=True).copy()
        profiles["UserID"] = profiles["UserID"].astype(str)
        num_cols = [
            col
            for col in profiles.select_dtypes(include="number").columns
            if col not in NON_BEHAVIORAL_PROFILE_COLUMNS
        ]
        if num_cols and len(profiles) >= 2:
            scaled = StandardScaler().fit_transform(profiles[num_cols].fillna(0))
            sim_mat = cosine_similarity(scaled)
            uids = profiles["UserID"].tolist()
            for idx, uid in enumerate(uids):
                order = np.argsort(-sim_mat[idx], kind="stable")
                similar_users_map[uid] = [
                    uids[j] for j in order if j != idx
                ][:20]

    popularity_by_date: dict[pd.Timestamp, pd.Series] = {}
    eval_records = []
    for user_id, user_events in events.groupby("UserID", sort=False):
        if len(user_events) < 3:
            continue
        target = user_events.iloc[-1]
        target_date = target["TransactionDate"]
        history_events = user_events.loc[user_events["TransactionDate"] < target_date]
        if history_events["CourseID"].nunique() < 2:
            continue

        earlier_events = events.loc[events["TransactionDate"] < target_date]
        if target_date not in popularity_by_date:
            popularity_by_date[target_date] = earlier_events["CourseID"].value_counts()
        popularity = popularity_by_date[target_date]
        history = history_events["CourseID"].tolist()
        seen_courses = set(history)
        target_course = target["CourseID"]
        target_category = str(category_by_course.get(target_course, ""))
        unseen_count = max(total_courses - len(seen_courses), 1)
        unseen_same_cat = int(
            category_by_course.drop(index=list(seen_courses), errors="ignore")
            .eq(target_category)
            .sum()
        )

        ranked_lists: dict[str, list[str]] = {}
        ranked_lists["Rating"] = (
            course_catalog.loc[~course_catalog["CourseID"].isin(seen_courses)]
            .sort_values(["CourseRating", "CourseID"], ascending=[False, True], kind="stable")["CourseID"]
            .head(max_cutoff)
            .tolist()
        )
        ranked_lists["Popularity"] = (
            _ordered_candidates([], course_catalog, popularity, seen_courses=seen_courses)["CourseID"]
            .head(max_cutoff)
            .tolist()
        )
        ranked_lists["Category-personalized"] = (
            _ordered_candidates(history, course_catalog, popularity, seen_courses=seen_courses)["CourseID"]
            .head(max_cutoff)
            .tolist()
        )
        ranked_lists[f"Category + Rating ({rating_weight:.1f})"] = (
            _ordered_candidates(
                history,
                course_catalog,
                popularity,
                seen_courses=seen_courses,
                rating_weight=rating_weight,
            )["CourseID"]
            .head(max_cutoff)
            .tolist()
        )
        ranked_lists[f"Content + Pop + Rating ({rating_weight:.1f})"] = (
            _ordered_candidates(
                history,
                course_catalog,
                popularity,
                seen_courses=seen_courses,
                rating_weight=rating_weight,
                use_content_similarity=True,
            )["CourseID"]
            .head(max_cutoff)
            .tolist()
        )

        if use_descriptive_hybrid:
            c_pop = popularity
            cid_cluster = cluster_map.get(user_id, -1)
            if cid_cluster >= 0:
                cache_key = (target_date, cid_cluster)
                if cache_key not in pre_cluster_tx:
                    cluster_uids = {u for u, c in cluster_map.items() if c == cid_cluster}
                    sub_tx = earlier_events.loc[earlier_events["UserID"].isin(cluster_uids)]
                    pre_cluster_tx[cache_key] = (
                        sub_tx["CourseID"].value_counts() if not sub_tx.empty else popularity
                    )
                c_pop = pre_cluster_tx[cache_key]

            hybrid_df = _ordered_candidates(
                history,
                course_catalog,
                c_pop,
                seen_courses=seen_courses,
                rating_weight=rating_weight,
                use_content_similarity=True,
            )
            sim_ids = similar_users_map.get(user_id, [])
            if sim_ids:
                sim_pop = earlier_events.loc[
                    earlier_events["UserID"].isin(sim_ids), "CourseID"
                ].value_counts()
                raw_sim = pd.to_numeric(
                    hybrid_df["CourseID"].map(sim_pop), errors="coerce"
                ).fillna(0.0)
                max_sim = raw_sim.max() if not hybrid_df.empty else 0.0
                if max_sim > 0:
                    hybrid_df["relevance_score"] = (
                        hybrid_df["relevance_score"] + (raw_sim / max_sim).mul(0.1)
                    )
                    hybrid_df = hybrid_df.sort_values(
                        ["relevance_score", "category_preference", "popularity", "CourseRating", "CourseID"],
                        ascending=[False, False, False, False, True],
                        kind="stable",
                    )
            ranked_lists["Full Hybrid (Cluster + Content + Similar + Rating)"] = (
                hybrid_df["CourseID"].head(max_cutoff).tolist()
            )

        eval_records.append(
            {
                "target_course": target_course,
                "target_category": target_category,
                "unseen_courses": unseen_count,
                "unseen_same_category_share": unseen_same_cat / unseen_count,
                "ranked": ranked_lists,
            }
        )

    out_rows = []
    if not eval_records:
        return pd.DataFrame()
    n_users = len(eval_records)
    baseline_cat_share = float(np.mean([r["unseen_same_category_share"] for r in eval_records]))

    for cutoff in cutoffs:
        exp_hits = [min(cutoff, r["unseen_courses"]) / r["unseen_courses"] for r in eval_records]
        exp_mrr = [_harmonic_number(min(cutoff, r["unseen_courses"])) / r["unseen_courses"] for r in eval_records]
        out_rows.append(
            {
                "model": "Uniform-random (expected)",
                "cutoff": cutoff,
                "users_evaluated": n_users,
                "hit_rate": float(np.mean(exp_hits)),
                "precision_at_k": float(np.mean(exp_hits)) / cutoff,
                "mean_reciprocal_rank": float(np.mean(exp_mrr)),
                "category_match_rate": baseline_cat_share,
                "engagement_lift_proxy": 0.0,
                "evaluation_note": "Analytical random baseline",
            }
        )
        for name, note in strategies:
            hits, precs, mrrs, cat_rates = [], [], [], []
            for r in eval_records:
                top_k = r["ranked"][name][:cutoff]
                try:
                    rank = top_k.index(r["target_course"]) + 1
                except ValueError:
                    rank = 0
                hit = float(rank > 0)
                hits.append(hit)
                precs.append(hit / cutoff)
                mrrs.append(1.0 / rank if rank else 0.0)
                cats = category_by_course.reindex(top_k)
                cat_rates.append(float(cats.eq(r["target_category"]).mean()) if len(cats) else 0.0)
            mean_cat = float(np.mean(cat_rates))
            out_rows.append(
                {
                    "model": name,
                    "cutoff": cutoff,
                    "users_evaluated": n_users,
                    "hit_rate": float(np.mean(hits)),
                    "precision_at_k": float(np.mean(precs)),
                    "mean_reciprocal_rank": float(np.mean(mrrs)),
                    "category_match_rate": mean_cat,
                    "engagement_lift_proxy": mean_cat - baseline_cat_share,
                    "evaluation_note": note,
                }
            )
    return pd.DataFrame(out_rows)


def _harmonic_number(k: int) -> float:
    return sum(1.0 / rank for rank in range(1, k + 1))


def evaluate_recommender(
    transactions: pd.DataFrame,
    courses: pd.DataFrame,
    cutoffs: tuple[int, ...] = (5, 10),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare category personalization against popularity, rating, and random baselines."""
    events = transactions.copy()
    events["TransactionDate"] = parse_transaction_dates(events["TransactionDate"])
    events = events.dropna(subset=["TransactionDate"])
    events["CourseID"] = events["CourseID"].astype(str)
    course_catalog = courses.copy()
    course_catalog["CourseID"] = course_catalog["CourseID"].astype(str)
    course_catalog = course_catalog.drop_duplicates(subset="CourseID")
    sort_cols = ["TransactionDate"]
    if "TransactionID" in events.columns:
        sort_cols.append("TransactionID")
    events = events.sort_values(sort_cols, kind="stable")

    category_by_course = course_catalog.set_index("CourseID")["CourseCategory"]
    total_courses = len(course_catalog)
    if not cutoffs or any(isinstance(c, bool) or c < 1 or c > 10 for c in cutoffs):
        raise ValueError(
            f"cutoffs must be a non-empty tuple of integers between 1 and 10, got {cutoffs}"
        )
    max_cutoff = 10

    rows = []
    popularity_by_date: dict[pd.Timestamp, pd.Series] = {}
    for user_id, user_events in events.groupby("UserID", sort=False):
        if len(user_events) < 3:
            continue

        target = user_events.iloc[-1]
        target_date = target["TransactionDate"]
        history_events = user_events.loc[
            user_events["TransactionDate"] < target_date
        ]
        if history_events["CourseID"].nunique() < 2:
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
        rating_ranked = course_catalog.loc[
            ~course_catalog["CourseID"].isin(seen_courses)
        ].sort_values(
            ["CourseRating", "CourseID"],
            ascending=[False, True],
            kind="stable",
        )
        target_course = target["CourseID"]
        target_category = (
            str(category_by_course.loc[target_course])
            if target_course in category_by_course.index
            else ""
        )
        unseen_count = max(total_courses - len(seen_courses), 1)
        unseen_same_category = int(
            category_by_course.drop(index=list(seen_courses), errors="ignore")
            .eq(target_category)
            .sum()
        )
        rows.append(
            {
                "UserID": user_id,
                "target_course": target_course,
                "target_category": target_category,
                "target_date": target_date.date().isoformat(),
                "training_enrolments": len(history),
                "unseen_courses": unseen_count,
                "unseen_same_category_share": unseen_same_category / unseen_count,
                "popularity_top_10": popular["CourseID"].head(max_cutoff).tolist(),
                "personalized_top_10": personalized["CourseID"]
                .head(max_cutoff)
                .tolist(),
                "rating_top_10": rating_ranked["CourseID"].head(max_cutoff).tolist(),
            }
        )

    predictions = pd.DataFrame(rows)
    metric_rows = []
    if not predictions.empty:
        for cutoff in cutoffs:
            expected_hits = [
                min(cutoff, unseen) / unseen
                for unseen in predictions["unseen_courses"].tolist()
            ]
            expected_mrr = [
                _harmonic_number(min(cutoff, unseen)) / unseen
                for unseen in predictions["unseen_courses"].tolist()
            ]
            metric_rows.append(
                {
                    "model": "Uniform-random (expected)",
                    "cutoff": cutoff,
                    "users_evaluated": len(predictions),
                    "hit_rate": float(np.mean(expected_hits)),
                    "precision_at_k": float(np.mean(expected_hits)) / cutoff,
                    "mean_reciprocal_rank": float(np.mean(expected_mrr)),
                    "category_match_rate": float(
                        predictions["unseen_same_category_share"].mean()
                    ),
                }
            )

        for model_name, column in (
            ("Rating", "rating_top_10"),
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
                    reciprocal_ranks.append(1.0 / rank if rank else 0.0)
                    ranked_categories = category_by_course.reindex(ranked)
                    category_match_rates.append(
                        float(ranked_categories.eq(row.target_category).mean())
                        if len(ranked_categories)
                        else 0.0
                    )
                metric_rows.append(
                    {
                        "model": model_name,
                        "cutoff": cutoff,
                        "users_evaluated": len(predictions),
                        "hit_rate": float(np.mean(hits)),
                        "precision_at_k": float(np.mean(precisions)),
                        "mean_reciprocal_rank": float(np.mean(reciprocal_ranks)),
                        "category_match_rate": float(np.mean(category_match_rates)),
                    }
                )

    return pd.DataFrame(metric_rows), predictions


def evaluate_hit_difference(
    predictions: pd.DataFrame,
    cutoff: int = 10,
    repetitions: int = 10000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Estimate paired hit-rate uncertainty at one cutoff with vectorized bootstrap."""
    if not 1 <= cutoff <= 10:
        raise ValueError(f"cutoff must be between 1 and 10, got {cutoff}")
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}")

    if predictions.empty:
        return pd.DataFrame(
            [
                {
                    "cutoff": cutoff,
                    "users_evaluated": 0,
                    "difference": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "personalized_only_hits": 0,
                    "popularity_only_hits": 0,
                    "two_sided_p_value": float("nan"),
                }
            ]
        )

    popularity_hits = np.asarray(
        [
            float(row.target_course in row.popularity_top_10[:cutoff])
            for row in predictions.itertuples(index=False)
        ],
        dtype=float,
    )
    personalized_hits = np.asarray(
        [
            float(row.target_course in row.personalized_top_10[:cutoff])
            for row in predictions.itertuples(index=False)
        ],
        dtype=float,
    )
    differences = personalized_hits - popularity_hits
    observed_difference = float(differences.mean())

    n_users = len(differences)
    rng = np.random.default_rng(seed)
    chunk_size = 1000
    bootstrap_parts = []
    remaining = repetitions
    while remaining > 0:
        current = min(chunk_size, remaining)
        indices = rng.integers(0, n_users, size=(current, n_users))
        bootstrap_parts.append(differences[indices].mean(axis=1))
        remaining -= current
    bootstrap_differences = np.concatenate(bootstrap_parts)

    personalized_only = int(
        ((personalized_hits == 1) & (popularity_hits == 0)).sum()
    )
    popularity_only = int(
        ((personalized_hits == 0) & (popularity_hits == 1)).sum()
    )
    discordant = personalized_only + popularity_only
    p_value = (
        float(binomtest(personalized_only, discordant, p=0.5).pvalue)
        if discordant
        else 1.0
    )

    return pd.DataFrame(
        [
            {
                "cutoff": cutoff,
                "users_evaluated": n_users,
                "difference": observed_difference,
                "ci_lower": float(np.quantile(bootstrap_differences, 0.025)),
                "ci_upper": float(np.quantile(bootstrap_differences, 0.975)),
                "personalized_only_hits": personalized_only,
                "popularity_only_hits": popularity_only,
                "two_sided_p_value": p_value,
            }
        ]
    )


def evaluate_recommender_temporal_splits(
    transactions: pd.DataFrame,
    courses: pd.DataFrame,
    split_dates: tuple[str, ...] = (
        "2025-03-01",
        "2025-06-01",
        "2025-09-01",
        "2025-12-01",
    ),
    cutoffs: tuple[int, ...] = (5, 10),
) -> pd.DataFrame:
    """Evaluate first eligible next event after repeated calendar cutoffs."""
    events = transactions.copy()
    events["TransactionDate"] = parse_transaction_dates(events["TransactionDate"])
    events["CourseID"] = events["CourseID"].astype(str)
    sort_cols = ["TransactionDate"]
    if "TransactionID" in events.columns:
        sort_cols.append("TransactionID")
    events = events.dropna(subset=["TransactionDate"]).sort_values(
        sort_cols,
        kind="stable",
    )
    course_catalog = courses.copy()
    course_catalog["CourseID"] = course_catalog["CourseID"].astype(str)
    course_catalog = course_catalog.drop_duplicates(subset="CourseID")
    total_courses = len(course_catalog)
    if not cutoffs or any(isinstance(c, bool) or c < 1 or c > 10 for c in cutoffs):
        raise ValueError(
            f"cutoffs must be a non-empty tuple of integers between 1 and 10, got {cutoffs}"
        )
    max_cutoff = 10

    split_rows = []
    for split_text in split_dates:
        split_date = pd.Timestamp(split_text)
        rows = []
        popularity_by_target_date: dict[pd.Timestamp, pd.Series] = {}

        for user_id, user_events in events.groupby("UserID", sort=False):
            targets = user_events.loc[user_events["TransactionDate"] >= split_date]
            if targets.empty:
                continue
            target = targets.iloc[0]
            target_date = target["TransactionDate"]
            history_events = user_events.loc[
                user_events["TransactionDate"] < target_date
            ]
            if history_events["CourseID"].nunique() < 2:
                continue

            if target_date not in popularity_by_target_date:
                earlier_events = events.loc[
                    events["TransactionDate"] < target_date
                ]
                popularity_by_target_date[target_date] = (
                    earlier_events["CourseID"].value_counts()
                )

            history = history_events["CourseID"].tolist()
            popularity = popularity_by_target_date[target_date]
            seen_courses = set(history)
            popular = _ordered_candidates(
                [],
                course_catalog,
                popularity,
                seen_courses=seen_courses,
            )
            personalized = _ordered_candidates(
                history,
                course_catalog,
                popularity,
                seen_courses=seen_courses,
            )
            rows.append(
                {
                    "UserID": user_id,
                    "target_course": target["CourseID"],
                    "unseen_courses": max(total_courses - len(seen_courses), 1),
                    "popularity_top_10": popular["CourseID"].head(max_cutoff).tolist(),
                    "personalized_top_10": personalized["CourseID"]
                    .head(max_cutoff)
                    .tolist(),
                }
            )

        predictions = pd.DataFrame(rows)
        for cutoff in cutoffs:
            if predictions.empty:
                split_rows.append(
                    {
                        "split_date": split_text,
                        "cutoff": cutoff,
                        "users_evaluated": 0,
                        "random_expected_hit_rate": float("nan"),
                        "popularity_hit_rate": float("nan"),
                        "personalized_hit_rate": float("nan"),
                        "difference": float("nan"),
                    }
                )
                continue

            random_expected = float(
                np.mean(
                    [
                        min(cutoff, unseen) / unseen
                        for unseen in predictions["unseen_courses"].tolist()
                    ]
                )
            )
            popularity_hits = [
                float(row.target_course in row.popularity_top_10[:cutoff])
                for row in predictions.itertuples(index=False)
            ]
            personalized_hits = [
                float(row.target_course in row.personalized_top_10[:cutoff])
                for row in predictions.itertuples(index=False)
            ]
            popularity_rate = float(np.mean(popularity_hits))
            personalized_rate = float(np.mean(personalized_hits))
            split_rows.append(
                {
                    "split_date": split_text,
                    "cutoff": cutoff,
                    "users_evaluated": len(predictions),
                    "random_expected_hit_rate": random_expected,
                    "popularity_hit_rate": popularity_rate,
                    "personalized_hit_rate": personalized_rate,
                    "difference": personalized_rate - popularity_rate,
                }
            )

    return pd.DataFrame(split_rows)


def main() -> None:
    transactions = pd.read_csv(RAW / "Transactions.csv", encoding="utf-8-sig")
    courses = pd.read_csv(RAW / "Courses.csv", encoding="utf-8-sig")
    metrics, predictions = evaluate_recommender(transactions, courses)
    hit_difference = evaluate_hit_difference(predictions, cutoff=10)
    temporal_splits = evaluate_recommender_temporal_splits(transactions, courses)
    processed_dir = ROOT / "data" / "processed"
    clusters_path = processed_dir / "learner_clusters.csv"
    features_path = processed_dir / "learner_features.csv"
    clusters_df = pd.read_csv(clusters_path, encoding="utf-8-sig") if clusters_path.exists() else None
    features_df = pd.read_csv(features_path, encoding="utf-8-sig") if features_path.exists() else None
    strategy_comparison = evaluate_hybrid_strategies(
        transactions,
        courses,
        cluster_assignments=clusters_df,
        learner_profiles=features_df,
    )

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(report_dir / "recommender_holdout_predictions.csv", index=False)
    metrics.to_csv(report_dir / "recommender_evaluation.csv", index=False)
    hit_difference.to_csv(report_dir / "recommender_hit_difference.csv", index=False)
    temporal_splits.to_csv(
        report_dir / "recommender_temporal_splits.csv", index=False
    )
    strategy_comparison.to_csv(
        report_dir / "recommender_strategy_comparison.csv", index=False
    )

    report = [
        "EduPro chronological recommender evaluation",
        "",
        "Protocol: hold out each eligible learner's latest enrolment; use only events",
        "strictly before its date for both learner history and global popularity.",
        "Eligibility: at least three total enrolments and at least two on earlier dates.",
        "Candidates already taken by that learner are excluded.",
        "Confidence labels are descriptive, not calibrated probabilities.",
        "category_match_rate is raw mean category overlap (not lift); depleted top",
        "categories naturally lower expected overlap under random unseen draws.",
        "",
        metrics.to_string(index=False) if not metrics.empty else "No eligible holdouts.",
        "",
        "Paired hit-rate uncertainty (Category-personalized minus Popularity, cutoff 10)",
        hit_difference.to_string(index=False),
        "",
        "Repeated calendar temporal splits",
        temporal_splits.to_string(index=False),
    ]
    (report_dir / "recommender_evaluation.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print("\n".join(report))


if __name__ == "__main__":
    main()
