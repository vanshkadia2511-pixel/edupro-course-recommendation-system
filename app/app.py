import html
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

st.set_page_config(page_title="EduPro Course Recommender", page_icon="🎓", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import parse_transaction_dates
from src.modeling import prepare_repeat_learner_matrix
from src.recommender import build_learning_path, recommend_for_user

MODE_EVALUATED = "Evaluated (Category + Popularity)"
MODE_HYBRID = "Hybrid Cluster-Aware (Client Brief)"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(
        ROOT / "data" / "raw" / "Users.csv",
        usecols=["UserID", "Age", "Gender"],
        encoding="utf-8-sig",
    )
    courses = pd.read_csv(ROOT / "data" / "raw" / "Courses.csv", encoding="utf-8-sig")
    transactions = pd.read_csv(
        ROOT / "data" / "raw" / "Transactions.csv", encoding="utf-8-sig"
    )
    clusters = pd.read_csv(
        ROOT / "data" / "processed" / "learner_clusters.csv", encoding="utf-8-sig"
    )
    required_courses = {
        "CourseID",
        "CourseName",
        "CourseCategory",
        "CourseLevel",
        "CourseType",
        "CourseRating",
    }
    required_transactions = {"UserID", "CourseID"}
    required_clusters = {"UserID", "cluster"}
    if (
        not required_courses.issubset(courses.columns)
        or not required_transactions.issubset(transactions.columns)
        or not required_clusters.issubset(clusters.columns)
    ):
        raise ValueError("One or more required dataset columns are missing.")
    users["UserID"] = users["UserID"].astype(str)
    courses["CourseID"] = courses["CourseID"].astype(str)
    transactions["UserID"] = transactions["UserID"].astype(str)
    transactions["CourseID"] = transactions["CourseID"].astype(str)
    clusters["UserID"] = clusters["UserID"].astype(str)
    return users, courses, transactions, clusters


@st.cache_data
def load_csv_if_exists(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if path.exists():
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
            return pd.DataFrame()
    return pd.DataFrame()


@st.cache_data
def load_features() -> pd.DataFrame:
    features = load_csv_if_exists(str(ROOT / "data" / "processed" / "learner_features.csv"))
    if not features.empty:
        features["UserID"] = features["UserID"].astype(str)
    return features


@st.cache_data
def compute_repeat_learner_pca(
    features: pd.DataFrame, clusters: pd.DataFrame
) -> pd.DataFrame:
    repeat, matrix = prepare_repeat_learner_matrix(features)
    if len(repeat) < 2:
        return pd.DataFrame()
    # prepare_repeat_learner_matrix already returns standardized features.
    projection = PCA(n_components=2, random_state=2026).fit_transform(matrix)
    cluster_labels = (
        repeat[["UserID"]]
        .merge(clusters[["UserID", "cluster"]], on="UserID", how="left")["cluster"]
        .fillna(-1)
        .astype(int)
    )
    return pd.DataFrame(
        {
            "PC1": projection[:, 0],
            "PC2": projection[:, 1],
            "cluster": cluster_labels.astype(str).to_numpy(),
        }
    )


def render_course_card(
    rank_label: str,
    row,
    courses_by_id: pd.DataFrame,
) -> None:
    if row.CourseID not in courses_by_id.index:
        return
    course_row = courses_by_id.loc[row.CourseID]
    safe_name = html.escape(str(row.CourseName))
    safe_category = html.escape(str(row.CourseCategory))
    safe_level = html.escape(str(course_row["CourseLevel"]))
    safe_type = html.escape(str(course_row["CourseType"]))
    safe_rating = html.escape(f"{float(course_row['CourseRating']):.2f}")
    safe_reason = html.escape(str(getattr(row, "reason_text", "")))
    safe_warning = html.escape(str(getattr(row, "metadata_warning", "")))
    reason_html = (
        f'<div class="reason">Why recommended: {safe_reason}</div>'
        if safe_reason
        else ""
    )
    warn_html = (
        f'<div class="warn-tag">Catalogue check: {safe_warning}</div>'
        if safe_warning
        else ""
    )
    st.markdown(
        f"""
        <div class="course-card">
          <strong>{html.escape(rank_label)}. {safe_name}</strong>
          <div class="muted">{safe_category} | {safe_level} | {safe_type} | Rating {safe_rating}/5</div>
          {reason_html}
          {warn_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


try:
    users, courses, transactions, clusters = load_data()
except (FileNotFoundError, pd.errors.EmptyDataError, KeyError, ValueError):
    st.error("Required project datasets are unavailable or incomplete.")
    st.stop()

features = load_features()
cluster_profile = load_csv_if_exists(str(ROOT / "reports" / "cluster_profile.csv"))
cluster_metadata = load_csv_if_exists(str(ROOT / "reports" / "cluster_metadata.csv"))
cluster_eval = load_csv_if_exists(str(ROOT / "reports" / "cluster_evaluation.csv"))
segment_comparison = load_csv_if_exists(str(ROOT / "reports" / "segment_comparison.csv"))
encoding_impact = load_csv_if_exists(str(ROOT / "reports" / "clustering_encoding_impact.csv"))
redundancy_impact = load_csv_if_exists(
    str(ROOT / "reports" / "clustering_redundancy_impact.csv")
)
intra_similarity = load_csv_if_exists(str(ROOT / "reports" / "intra_cluster_similarity.csv"))
metrics = load_csv_if_exists(str(ROOT / "reports" / "recommender_evaluation.csv"))
hit_difference = load_csv_if_exists(str(ROOT / "reports" / "recommender_hit_difference.csv"))
temporal_splits = load_csv_if_exists(
    str(ROOT / "reports" / "recommender_temporal_splits.csv")
)
strategy_comparison = load_csv_if_exists(
    str(ROOT / "reports" / "recommender_strategy_comparison.csv")
)
elbow_fig_path = ROOT / "reports" / "figures" / "08_elbow_and_silhouette.png"

st.markdown(
    """
    <style>
      .block-container { max-width: 1220px; padding-top: 2.0rem; }
      [data-testid="stMetric"] {
        background: #f4f7f5; border: 1px solid #dfe6e1;
        border-radius: 8px; padding: 12px; color: #1c2822;
      }
      [data-testid="stMetricLabel"],
      [data-testid="stMetricLabel"] p,
      [data-testid="stMetricValue"],
      [data-testid="stMetricValue"] div {
        color: #1c2822;
      }
      [data-testid="stMetricValue"] {
        font-size: clamp(1.35rem, 2.5vw, 2.1rem);
      }
      .st-key-learner_profile_metrics [data-testid="stMetric"],
      [data-testid="stExpander"] [data-testid="stMetric"] {
        padding: 8px 9px;
      }
      .st-key-learner_profile_metrics [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
      [data-testid="stExpander"] [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] {
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
        overflow-wrap: break-word;
      }
      .st-key-learner_profile_metrics [data-testid="stMetricLabel"] p,
      [data-testid="stExpander"] [data-testid="stMetricLabel"] p {
        font-size: clamp(0.72rem, 1.0vw, 0.80rem);
        line-height: 1.25;
        white-space: normal;
      }
      .st-key-learner_profile_metrics [data-testid="stMetricValue"],
      [data-testid="stExpander"] [data-testid="stMetricValue"] {
        font-size: clamp(1.0rem, 1.6vw, 1.35rem);
      }
      .st-key-learner_profile_metrics [data-testid="stMetricValue"] div,
      [data-testid="stExpander"] [data-testid="stMetricValue"] div {
        font-size: inherit;
      }
      .course-card {
        border: 1px solid #dfe6e1; border-radius: 8px;
        padding: 15px 16px; margin-bottom: 10px; background: white;
        color: #1c2822;
      }
      .muted { color: #5c6b63; font-size: 0.92rem; }
      .reason {
        color: #1f4e3d; font-size: 0.85rem; margin-top: 6px;
        background: #eef5f0; padding: 5px 9px; border-radius: 5px;
      }
      .warn-tag {
        color: #8a4b08; font-size: 0.82rem; margin-top: 5px;
        background: #fff4e5; padding: 4px 8px; border-radius: 5px;
      }
      .segment-card {
        border: 1px solid #dfe6e1; border-radius: 10px;
        padding: 14px; background: #fafcfb; margin-bottom: 10px;
        color: #1c2822;
      }
      .course-card strong, .segment-card strong { color: #12372a; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("EduPro course recommender")
st.caption(
    "Privacy-safe learner intelligence, segment comparison, learning paths, and transparent "
    "model evidence (PII-free CSVs; zero names or emails loaded)"
)

left, right = st.columns([1.2, 2.8], gap="medium")

with left:
    st.subheader("Learner profile explorer")
    learner_ids = sorted(transactions["UserID"].dropna().astype(str).unique().tolist())
    selected_user = st.selectbox("Learner ID", learner_ids)

    learner_matches = users.loc[users["UserID"].eq(selected_user)]
    learner_cluster_matches = clusters.loc[clusters["UserID"].eq(selected_user)]

    if learner_matches.empty:
        st.error("Learner details are unavailable.")
        st.stop()
    learner = learner_matches.iloc[0]

    age_value = pd.to_numeric(learner["Age"], errors="coerce")
    gender_missing = pd.isna(learner["Gender"]) or str(learner["Gender"]).strip() == ""
    if pd.isna(age_value) or gender_missing:
        st.warning("Some learner context is unavailable.")
    with st.container(key="learner_profile_metrics"):
        c1, c2 = st.columns(2)
        if not pd.isna(age_value):
            c1.metric("Age", int(age_value))
        if not gender_missing:
            c2.metric("Gender", str(learner["Gender"]))

    if learner_cluster_matches.empty or pd.isna(learner_cluster_matches.iloc[0]["cluster"]):
        st.info("No descriptive segment: cluster data is unavailable")
    else:
        cluster_number = int(learner_cluster_matches.iloc[0]["cluster"])
        if cluster_number == -1:
            st.info("No descriptive segment: fewer than two enrolments")
        else:
            st.caption(
                f"Descriptive segment {cluster_number}; weak separation—do not interpret it as a personality."
            )

    learner_profile = features.loc[features["UserID"].eq(selected_user)]
    if not learner_profile.empty:
        profile_row = learner_profile.iloc[0]
        with st.expander("9 engineered learner features", expanded=True):
            f_left, f_right = st.columns(2)
            f_left.metric("Enrolments", int(profile_row.get("enrolment_count", 0)))
            f_right.metric(
                "Avg / category",
                f"{float(profile_row.get('average_courses_per_category', 0.0)):.2f}",
            )
            f_left.metric(
                "Freq / 30d",
                f"{float(profile_row.get('enrollment_frequency', 0.0)):.2f}",
            )
            f_right.metric(
                "Diversity",
                int(profile_row.get("category_diversity", 0)),
            )
            f_left.metric(
                "Avg spend",
                f"{float(profile_row.get('average_spend', 0.0)):.2f}",
            )
            f_right.metric(
                "Avg rating",
                f"{float(profile_row.get('average_course_rating', 0.0)):.2f}",
            )
            st.caption(
                f"**Preferred category:** {profile_row.get('preferred_category', 'N/A')}  \n"
                f"**Preferred level:** {profile_row.get('preferred_level', 'N/A')}  \n"
                f"**Depth ratio (Adv/(Beg+Adv)):** {float(profile_row.get('learning_depth_ratio', 0.0)):.3f}  \n"
                f"**Depth slope (OLS):** {float(profile_row.get('learning_depth_index', 0.0)):+.3f}"
            )

    st.divider()
    engine_mode = st.radio(
        "Recommendation mode",
        [MODE_EVALUATED, MODE_HYBRID],
        index=0,
        help="Default uses the strictly evaluated category + popularity baseline. Hybrid enables cluster popularity, content similarity, similar learners, and rating weighting from the client brief.",
    )
    view_mode = st.radio(
        "Display view",
        ["Ranked list", "Learning path"],
        index=0,
        horizontal=True,
    )
    limit = st.slider("Recommendations", min_value=3, max_value=10, value=5)
    category_filter = st.selectbox(
        "Category filter",
        ["All"] + sorted(courses["CourseCategory"].dropna().unique().tolist()),
    )
    level_filter = st.selectbox(
        "Level filter",
        ["All"] + sorted(courses["CourseLevel"].dropna().unique().tolist()),
    )

with right:
    history = (
        transactions.loc[transactions["UserID"].eq(selected_user)]
        .merge(
            courses[["CourseID", "CourseName", "CourseCategory", "CourseLevel"]],
            on="CourseID",
            how="left",
        )
        .copy()
    )
    if "TransactionDate" in history:
        history["TransactionDate"] = parse_transaction_dates(history["TransactionDate"])
        sort_cols = ["TransactionDate"]
        if "TransactionID" in history.columns:
            sort_cols.append("TransactionID")
        history = history.sort_values(sort_cols, ascending=False, kind="stable")

    tab_recommendations, tab_history, tab_segments, tab_evidence = st.tabs(
        ["Recommendations & paths", "Learning history", "Segments & comparison", "Model evidence"]
    )

    with tab_recommendations:
        if engine_mode == MODE_EVALUATED:
            recommendations = recommend_for_user(
                selected_user,
                transactions,
                courses,
                limit=limit,
                category_filter=None if category_filter == "All" else category_filter,
                level_filter=None if level_filter == "All" else level_filter,
                include_details=True,
            )
        else:
            st.warning(
                "Hybrid Cluster-Aware mode enables client-brief components (cluster popularity, "
                "content similarity, similar-learner signal, rating weight 0.5). Full-dataset "
                "cluster/profile lookups are descriptive only—see Model evidence for leak-free vs. hybrid comparisons."
            )
            recommendations = recommend_for_user(
                selected_user,
                transactions,
                courses,
                limit=limit,
                cluster_assignments=clusters,
                learner_profiles=features if not features.empty else None,
                category_filter=None if category_filter == "All" else category_filter,
                level_filter=None if level_filter == "All" else level_filter,
                rating_weight=0.5,
                use_content_similarity=True,
                include_details=True,
            )

        first = recommendations.iloc[0] if not recommendations.empty else None
        if first is not None:
            confidence = str(first["confidence"])
            basis = str(first["recommendation_basis"])
            if confidence == "Low":
                st.warning("Low confidence: this learner has fewer than two enrolments.")
            else:
                st.info("Provisional: recommendations use historical patterns with glass-box score breakdowns.")
            st.caption(basis)

        if recommendations.empty:
            if category_filter != "All" or level_filter != "All":
                st.info("No unseen courses match the selected category and level filters.")
            else:
                st.error("No unseen courses are available for this learner.")
        else:
            courses_by_id = courses.drop_duplicates(subset="CourseID").set_index("CourseID")
            st.caption(
                "Level labels are catalogue metadata, not a validated prerequisite or mastery sequence."
            )
            if view_mode == "Ranked list":
                st.subheader("Recommended courses")
                for rank, row in enumerate(recommendations.itertuples(index=False), start=1):
                    render_course_card(str(rank), row, courses_by_id)
            else:
                st.subheader("Recommended learning path")
                path_df = build_learning_path(recommendations, courses)
                for stage_label in path_df["stage_label"].drop_duplicates().tolist():
                    st.markdown(f"#### {stage_label}")
                    stage_rows = path_df.loc[path_df["stage_label"].eq(stage_label)]
                    for row in stage_rows.itertuples(index=False):
                        render_course_card(f"#{int(row.original_rank)}", row, courses_by_id)

    with tab_history:
        st.subheader("Enrolment history")
        if history.empty:
            st.caption("No enrolments found.")
        else:
            shown_columns = ["CourseName", "CourseCategory", "CourseLevel", "TransactionDate"]
            st.dataframe(
                history[shown_columns].reset_index(drop=True),
                width="stretch",
                hide_index=True,
            )
            h1, h2 = st.columns(2)
            with h1:
                cat_counts = history["CourseCategory"].value_counts()
                fig, ax = plt.subplots(figsize=(5, 2.8))
                cat_counts.sort_values().plot.barh(ax=ax, color="#2e7d32")
                ax.set_title("Enrolments by category")
                ax.set_xlabel("Courses")
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            with h2:
                lvl_counts = history["CourseLevel"].value_counts().reindex(
                    ["Beginner", "Intermediate", "Advanced"], fill_value=0
                )
                fig, ax = plt.subplots(figsize=(5, 2.8))
                lvl_counts.plot.bar(ax=ax, color=["#66bb6a", "#42a5f5", "#ef6c00"])
                ax.set_title("Enrolments by level")
                ax.set_ylabel("Courses")
                ax.tick_params(axis="x", rotation=0)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)

    with tab_segments:
        st.subheader("Segment dashboard & comparison panels")
        sil_text = (
            f"{float(cluster_profile['silhouette'].iloc[0]):.3f}"
            if (
                not cluster_profile.empty
                and "silhouette" in cluster_profile.columns
                and pd.notna(cluster_profile["silhouette"].iloc[0])
            )
            else "unavailable"
        )
        st.caption(
            "Repeat-learners only. K-means `k=3` is descriptive and weakly separated "
            f"(current silhouette approximately {sil_text})."
        )

        if not segment_comparison.empty:
            st.markdown("#### Side-by-side segment comparison")
            panel_cols = st.columns(len(segment_comparison))
            for col, seg in zip(panel_cols, segment_comparison.itertuples(index=False)):
                with col:
                    safe_top = html.escape(str(seg.top_categories))
                    st.markdown(
                        f"""
                        <div class="segment-card">
                          <strong>Segment {int(seg.cluster)}</strong> ({int(seg.learner_count)} learners · {float(seg.learner_share_pct):.2f}%)
                          <div class="muted">Median enrolments: <b>{float(seg.median_enrolments):.1f}</b> (mean {float(seg.mean_enrolments):.2f})</div>
                          <div class="muted">Median spend: <b>{float(seg.median_spend):.2f}</b> · Paid share: {float(seg.paid_share_pct):.1f}%</div>
                          <div class="muted">Intra-cluster cosine sim: <b>{float(seg.intra_cluster_cosine_sim):.4f}</b></div>
                          <div class="muted">Level mix: B {float(seg.beginner_share_pct):.1f}% / I {float(seg.intermediate_share_pct):.1f}% / A {float(seg.advanced_share_pct):.1f}%</div>
                          <div class="muted">Top categories: {safe_top}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
            x_labels = [f"Seg {int(c)}" for c in segment_comparison["cluster"]]
            axes[0].bar(x_labels, segment_comparison["median_spend"], color="#2e7d32")
            axes[0].set_title("Median spend")
            axes[1].bar(x_labels, segment_comparison["median_enrolments"], color="#1565c0")
            axes[1].set_title("Median enrolments")
            axes[2].bar(x_labels, segment_comparison["intra_cluster_cosine_sim"], color="#6a1b9a")
            axes[2].set_title("Intra-cluster cosine sim")
            axes[2].set_ylim(0, 1.0)
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)

        if not cluster_eval.empty or elbow_fig_path.exists():
            st.markdown("#### Elbow & Silhouette validation (k = 2 to 6)")
            if elbow_fig_path.exists():
                st.image(str(elbow_fig_path), width="stretch")
            elif not cluster_eval.empty:
                fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
                axes[0].plot(cluster_eval["k"], cluster_eval["inertia"], marker="o")
                axes[0].set_title("Elbow Method (Inertia)")
                axes[1].plot(cluster_eval["k"], cluster_eval["silhouette"], marker="s")
                axes[1].set_title("Silhouette Score")
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)

        if not features.empty and "enrolment_count" in features.columns:
            repeat_features = features.loc[features["enrolment_count"] >= 2]
            if len(repeat_features) >= 2:
                st.markdown("#### 2D PCA projection (repeat learners)")
                plot_data = compute_repeat_learner_pca(features, clusters)
                if not plot_data.empty:
                    fig, ax = plt.subplots(figsize=(8, 3.8))
                    for label in sorted(plot_data["cluster"].unique()):
                        subset = plot_data.loc[plot_data["cluster"].eq(label)]
                        ax.scatter(
                            subset["PC1"],
                            subset["PC2"],
                            s=12,
                            alpha=0.65,
                            label=f"Cluster {label}",
                        )
                    ax.set_xlabel("Principal component 1")
                    ax.set_ylabel("Principal component 2")
                    ax.legend(title="Segment", loc="upper left", bbox_to_anchor=(1.02, 1))
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                    st.caption(
                        "PCA is a two-dimensional descriptive view of repeat learners only, "
                        "not the clustering validation method or evidence of strong separation."
                    )

        with st.expander("Detailed clustering tables, encoding & redundancy audits"):
            if not cluster_profile.empty:
                st.caption("Cluster profile")
                st.dataframe(cluster_profile, width="stretch", hide_index=True)
            if not intra_similarity.empty:
                st.caption("Intra-cluster behavioral consistency (mean cosine similarity)")
                st.dataframe(intra_similarity, width="stretch", hide_index=True)
            if not encoding_impact.empty:
                st.caption("Categorical encoding sensitivity (core 24 numeric vs. + one-hot Gender)")
                st.dataframe(encoding_impact, width="stretch", hide_index=True)
            if not redundancy_impact.empty:
                st.caption("Redundancy impact audit (core 24 vs. full 27 including activity counts)")
                st.dataframe(redundancy_impact, width="stretch", hide_index=True)
            if not cluster_metadata.empty:
                st.caption("Cluster metadata")
                st.dataframe(cluster_metadata, width="stretch", hide_index=True)

    with tab_evidence:
        st.subheader("Offline holdout evidence")
        if metrics.empty:
            st.caption("Evaluation report is unavailable.")
        else:
            headline = metrics.loc[metrics["cutoff"].eq(10)]
            if not headline.empty:
                metric_cols = st.columns(2)
                for idx, metric_row in enumerate(headline.itertuples(index=False)):
                    label = str(metric_row.model)
                    hit_rate = float(metric_row.hit_rate) * 100
                    mrr = float(metric_row.mean_reciprocal_rank)
                    metric_cols[idx % 2].metric(
                        label, f"{hit_rate:.1f}% hit rate", f"MRR {mrr:.3f}"
                    )
            st.dataframe(metrics, width="stretch", hide_index=True)

        if not strategy_comparison.empty:
            st.markdown("#### Client-brief strategy comparison (cutoff 10)")
            comp_10 = strategy_comparison.loc[strategy_comparison["cutoff"].eq(10)].copy()
            if not comp_10.empty:
                fig, ax = plt.subplots(figsize=(9, 3.6))
                short_names = [m.replace(" (Cluster + Content + Similar + Rating)", " (Full)") for m in comp_10["model"]]
                colors = [
                    "#ef6c00" if "Descriptive only" in str(n) else "#1565c0"
                    for n in comp_10["evaluation_note"]
                ]
                ax.barh(short_names, comp_10["hit_rate"].astype(float) * 100, color=colors)
                ax.set_xlabel("Hit rate @ 10 (%)")
                ax.set_title("Strategy comparison (orange = descriptive, not strictly leak-free)")
                ax.invert_yaxis()
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            st.dataframe(strategy_comparison, width="stretch", hide_index=True)
            st.caption(
                "`engagement_lift_proxy` = `category_match_rate` minus mean unseen same-category share. "
                "It is an offline category-overlap proxy only, NOT measured live engagement lift."
            )

        if not hit_difference.empty:
            st.caption("Paired hit-rate uncertainty (Category-personalized minus Popularity, cutoff 10)")
            st.dataframe(hit_difference, width="stretch", hide_index=True)

        if not temporal_splits.empty:
            st.caption("Repeated calendar temporal splits (Category-personalized minus Popularity)")
            split_10 = temporal_splits.loc[temporal_splits["cutoff"].eq(10)].copy()
            if not split_10.empty and {"popularity_hit_rate", "personalized_hit_rate"}.issubset(
                split_10.columns
            ):
                fig, ax = plt.subplots(figsize=(8, 3.6))
                x_pos = range(len(split_10))
                labels = split_10["split_date"].astype(str).tolist()
                ax.plot(
                    x_pos,
                    split_10["personalized_hit_rate"].astype(float) * 100,
                    marker="o",
                    label="Category-personalized",
                )
                ax.plot(
                    x_pos,
                    split_10["popularity_hit_rate"].astype(float) * 100,
                    marker="s",
                    label="Popularity",
                )
                if "random_expected_hit_rate" in split_10.columns:
                    ax.plot(
                        x_pos,
                        split_10["random_expected_hit_rate"].astype(float) * 100,
                        marker="^",
                        linestyle="--",
                        label="Uniform-random (expected)",
                    )
                ax.set_xticks(list(x_pos))
                ax.set_xticklabels(labels)
                ax.set_ylabel("Hit rate at cutoff 10 (%)")
                ax.set_title("Temporal split hit rate@10 comparison")
                ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
            st.dataframe(temporal_splits, width="stretch", hide_index=True)

        st.caption(
            "Holdouts use only earlier transactions and exclude courses already "
            "taken by the learner."
        )
        st.warning(
            "This report validates category-personalized ranking against popularity. "
            "It does not validate live outcome lift. On saved offline checks, the "
            "paired cutoff-10 difference is not statistically significant and all "
            "repeated temporal splits were negative for category personalization."
        )
