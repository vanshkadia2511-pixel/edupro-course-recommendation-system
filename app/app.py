from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recommender import recommend_for_user


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(ROOT / "data" / "raw" / "Users.csv", usecols=["UserID", "Age", "Gender"])
    courses = pd.read_csv(ROOT / "data" / "raw" / "Courses.csv")
    transactions = pd.read_csv(ROOT / "data" / "raw" / "Transactions.csv")
    clusters = pd.read_csv(ROOT / "data" / "processed" / "learner_clusters.csv")
    users["UserID"] = users["UserID"].astype(str)
    transactions["UserID"] = transactions["UserID"].astype(str)
    clusters["UserID"] = clusters["UserID"].astype(str)
    return users, courses, transactions, clusters


@st.cache_data
def evaluation_metrics() -> pd.DataFrame:
    path = ROOT / "reports" / "recommender_evaluation.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


users, courses, transactions, clusters = load_data()
metrics = evaluation_metrics()

st.set_page_config(page_title="EduPro Course Recommender", page_icon="EP", layout="wide")

st.markdown(
    """
    <style>
      .block-container { max-width: 1180px; padding-top: 2.2rem; }
      [data-testid="stMetric"] {
        background: #f4f7f5; border: 1px solid #dfe6e1;
        border-radius: 8px; padding: 14px;
      }
      .course-card {
        border: 1px solid #dfe6e1; border-radius: 8px;
        padding: 16px; margin-bottom: 10px; background: white;
      }
      .muted { color: #65736b; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("EduPro course recommender")
st.caption("Privacy-safe learner recommendations based on enrolment history and course category patterns")

left, right = st.columns([1, 3], gap="large")

with left:
    st.subheader("Learner")
    learner_ids = sorted(transactions["UserID"].dropna().astype(str).unique().tolist())
    selected_user = st.selectbox("Learner ID", learner_ids)

    learner = users.loc[users["UserID"].eq(selected_user)].iloc[0]
    learner_cluster = clusters.loc[clusters["UserID"].eq(selected_user)].iloc[0]

    st.metric("Age", int(learner["Age"]))
    st.metric("Gender", str(learner["Gender"]))

    cluster_number = int(learner_cluster["cluster"])
    if cluster_number == -1:
        st.info("No cluster: fewer than two enrolments")
    else:
        st.success(f"Learner cluster: {cluster_number}")

    st.divider()
    limit = st.slider("Recommendations", min_value=3, max_value=10, value=5)

with right:
    history = (
        transactions.loc[transactions["UserID"].eq(selected_user)]
        .merge(courses[["CourseID", "CourseName", "CourseCategory", "CourseLevel"]], on="CourseID", how="left")
        .copy()
    )
    if "TransactionDate" in history:
        history["TransactionDate"] = pd.to_datetime(history["TransactionDate"], dayfirst=True, errors="coerce")
        history = history.sort_values(["TransactionDate", "TransactionID"], ascending=False, kind="stable")

    tab_recommendations, tab_history, tab_evidence = st.tabs(["Recommendations", "Learning history", "Model evidence"])

    with tab_recommendations:
        recommendations = recommend_for_user(selected_user, transactions, courses, limit=limit)

        first = recommendations.iloc[0] if not recommendations.empty else None
        if first is not None:
            confidence = str(first["confidence"])
            basis = str(first["recommendation_basis"])
            if confidence == "Low":
                st.warning("Low confidence: this learner has fewer than two enrolments.")
            else:
                st.info("Provisional: recommendations are based on category history and popularity.")
            st.caption(basis)

        if recommendations.empty:
            st.error("No unseen courses are available for this learner.")
        else:
            for rank, row in enumerate(recommendations.itertuples(index=False), start=1):
                course_row = courses.loc[courses["CourseID"].eq(row.CourseID)].iloc[0]
                st.markdown(
                    f"""
                    <div class="course-card">
                      <strong>{rank}. {row.CourseName}</strong>
                      <div class="muted">{row.CourseCategory} | {course_row['CourseLevel']} | {course_row['CourseType']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_history:
        st.subheader("Enrolment history")
        if history.empty:
            st.caption("No enrolments found.")
        else:
            shown_columns = ["CourseName", "CourseCategory", "CourseLevel", "TransactionDate"]
            st.dataframe(history[shown_columns].reset_index(drop=True), use_container_width=True, hide_index=True)

    with tab_evidence:
        st.subheader("Offline holdout evidence")
        if metrics.empty:
            st.caption("Evaluation report is unavailable.")
        else:
            headline = metrics.loc[metrics["cutoff"].eq(10)]
            if not headline.empty:
                m1, m2 = st.columns(2)
                for (metric_row, column) in zip(headline.itertuples(index=False), (m1, m2)):
                    label = str(metric_row.model)
                    hit_rate = float(metric_row.hit_rate) * 100
                    mrr = float(metric_row.mean_reciprocal_rank)
                    column.metric(label, f"{hit_rate:.1f}% hit rate", f"MRR {mrr:.3f}")
            st.dataframe(metrics, use_container_width=True, hide_index=True)

        st.caption("Holdouts use only earlier transactions and exclude courses already taken by the learner.")
