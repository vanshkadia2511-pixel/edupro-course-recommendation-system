from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches

ROOT = Path(__file__).resolve().parents[1]


def add_table(document: Document, df: pd.DataFrame) -> None:
    table = document.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    for column_number, column_name in enumerate(df.columns):
        table.rows[0].cells[column_number].text = str(column_name)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for column_number, value in enumerate(row.tolist()):
            if isinstance(value, float):
                cells[column_number].text = f"{value:.6g}" if pd.notna(value) else "N/A"
            else:
                cells[column_number].text = str(value)


def main() -> None:
    reports_dir = ROOT / "reports"
    processed_dir = ROOT / "data" / "processed"
    raw_dir = ROOT / "data" / "raw"

    users = pd.read_csv(raw_dir / "Users.csv", encoding="utf-8-sig", usecols=["UserID"])
    courses = pd.read_csv(raw_dir / "Courses.csv", encoding="utf-8-sig", usecols=["CourseID"])
    transactions = pd.read_csv(
        raw_dir / "Transactions.csv", encoding="utf-8-sig", usecols=["UserID", "TransactionID"]
    )
    enrol_counts = transactions.groupby("UserID").size()
    single_count = int((enrol_counts == 1).sum())
    repeat_count = int((enrol_counts >= 2).sum())

    cluster_profile = pd.read_csv(reports_dir / "cluster_profile.csv", encoding="utf-8-sig")
    cluster_metadata = pd.read_csv(reports_dir / "cluster_metadata.csv", encoding="utf-8-sig")
    cluster_evaluation = pd.read_csv(reports_dir / "cluster_evaluation.csv", encoding="utf-8-sig")
    hierarchical = pd.read_csv(reports_dir / "hierarchical_validation.csv", encoding="utf-8-sig")
    kmeans_stability = pd.read_csv(reports_dir / "kmeans_stability.csv", encoding="utf-8-sig")
    redundancy = pd.read_csv(
        reports_dir / "clustering_redundancy_impact.csv", encoding="utf-8-sig"
    )
    intra_similarity = pd.read_csv(
        reports_dir / "intra_cluster_similarity.csv", encoding="utf-8-sig"
    )
    encoding_impact_path = reports_dir / "clustering_encoding_impact.csv"
    encoding_impact = (
        pd.read_csv(encoding_impact_path, encoding="utf-8-sig")
        if encoding_impact_path.exists()
        else pd.DataFrame()
    )
    segment_comparison_path = reports_dir / "segment_comparison.csv"
    segment_comparison = (
        pd.read_csv(segment_comparison_path, encoding="utf-8-sig")
        if segment_comparison_path.exists()
        else pd.DataFrame()
    )
    strategy_comparison_path = reports_dir / "recommender_strategy_comparison.csv"
    strategy_comparison = (
        pd.read_csv(strategy_comparison_path, encoding="utf-8-sig")
        if strategy_comparison_path.exists()
        else pd.DataFrame()
    )
    metrics = pd.read_csv(reports_dir / "recommender_evaluation.csv", encoding="utf-8-sig")
    hit_difference = pd.read_csv(
        reports_dir / "recommender_hit_difference.csv", encoding="utf-8-sig"
    )
    temporal_splits = pd.read_csv(
        reports_dir / "recommender_temporal_splits.csv", encoding="utf-8-sig"
    )

    best_sil = float(cluster_profile["silhouette"].iloc[0]) if not cluster_profile.empty else float("nan")
    hier_sil = float(hierarchical["silhouette"].iloc[0]) if not hierarchical.empty else float("nan")

    metrics_10 = metrics.loc[metrics["cutoff"].eq(10)].set_index("model")
    diff_row = hit_difference.iloc[0]
    users_eval = int(diff_row["users_evaluated"])
    pop_hit_10 = float(metrics_10.loc["Popularity", "hit_rate"]) * 100
    pers_hit_10 = float(metrics_10.loc["Category-personalized", "hit_rate"]) * 100
    rand_hit_10 = (
        float(metrics_10.loc["Uniform-random (expected)", "hit_rate"]) * 100
        if "Uniform-random (expected)" in metrics_10.index
        else float("nan")
    )
    rating_hit_10 = (
        float(metrics_10.loc["Rating", "hit_rate"]) * 100
        if "Rating" in metrics_10.index
        else float("nan")
    )
    diff_pp = float(diff_row["difference"]) * 100
    ci_low_pp = float(diff_row["ci_lower"]) * 100
    ci_high_pp = float(diff_row["ci_upper"]) * 100
    p_value = float(diff_row["two_sided_p_value"])

    split_10 = temporal_splits.loc[temporal_splits["cutoff"].eq(10)]
    negative_splits = int((split_10["difference"] < 0).sum())
    total_splits = len(split_10)

    document = Document()
    document.add_heading(
        "EduPro Student Segmentation and Personalized Course Recommendation System", 0
    )
    document.add_paragraph("Project report (generated dynamically from saved CSV reports)")

    document.add_heading("1. Overview", level=1)
    document.add_paragraph(
        f"EduPro is a privacy-safe analysis and recommendation prototype built from "
        f"{len(users):,} learners ({single_count:,} single-enrolment, {repeat_count:,} repeat), "
        f"{len(courses):,} courses, and {len(transactions):,} enrolment transactions."
    )

    document.add_heading("2. Problem and Objectives", level=1)
    document.add_paragraph(
        "The project addresses one-size-fits-all course recommendations and limited "
        "learner-behavior understanding. It audits data quality, creates learner "
        "features, compares segmentation methods, and provides confidence-aware recommendations."
    )

    document.add_heading("3. Scope and Implemented Features", level=1)
    document.add_paragraph(
        "The implementation includes PII-safe feature generation, repeat-learner "
        "K-means clustering, hierarchical/GMM/DBSCAN validation, chronological holdout "
        "evaluation against popularity, rating, and uniform-random baselines, learner "
        "selection, unseen-course recommendations, and Streamlit evidence panels."
    )

    document.add_heading("4. Technology Stack", level=1)
    add_table(
        document,
        pd.DataFrame(
            [
                ("Python", "Analysis and application logic"),
                ("pandas", "Data loading and learner aggregation"),
                ("NumPy", "Numerical processing"),
                ("scikit-learn", "Scaling, K-means, hierarchical/GMM/DBSCAN clustering and PCA"),
                ("SciPy", "Statistical analysis and exact binomial McNemar testing"),
                ("Matplotlib", "Saved charts"),
                ("Streamlit", "Interactive dashboard"),
                ("pytest", "Automated tests"),
                ("python-docx", "DOCX report generation"),
            ],
            columns=["Technology", "Purpose"],
        ),
    )

    document.add_heading("5. Architecture and Workflow", level=1)
    document.add_paragraph(
        "Raw CSV data -> data audit -> PII-safe feature table -> repeat-learner "
        "segmentation and validation -> chronological recommender evaluation -> "
        "Streamlit dashboard and generated reports."
    )

    document.add_heading("6. Data and Privacy", level=1)
    document.add_paragraph(
        f"The final data audit checked {len(users):,} users, {len(courses):,} courses, "
        f"and {len(transactions):,} transactions. Public outputs exclude UserName, Email, "
        "TeacherName, and PaymentMethod. See reports/data_audit_report.txt for exact "
        "integrity checks and catalogue anomalies."
    )

    document.add_heading("7. Learner Features", level=1)
    features_path = processed_dir / "learner_features.csv"
    feature_note = (
        f" ({pd.read_csv(features_path, nrows=1).shape[1]} columns)"
        if features_path.exists()
        else ""
    )
    document.add_paragraph(
        f"The PII-free learner feature table{feature_note} includes enrolment count, "
        "distinct and category-diverse courses, average courses per category, "
        "enrolment frequency, average and total spend, preferred category and level "
        "(explicitly labelled 'Tie' when top shares tie), average course rating, "
        "category and level shares, learning_depth_ratio (Advanced / (Beginner + Advanced) "
        "ratio matching the client brief), and learning_depth_index (OLS linear slope of "
        "chronological course levels, Beginner=0 to Advanced=2)."
    )

    document.add_heading("8. Segmentation and Validation", level=1)
    document.add_paragraph(
        f"The repeat-learner K-means model (k=3, seed 2026) achieved silhouette {best_sil:.3f}; "
        f"Agglomerative validation at k=3 achieved {hier_sil:.3f}. Cluster assignments "
        "are labelled via segment_status ('repeat_assigned' vs 'insufficient_history')."
    )
    document.add_heading("Cluster evaluation (k=2..6)", level=2)
    add_table(document, cluster_evaluation)
    document.add_heading("Cluster metadata (k=3)", level=2)
    add_table(document, cluster_metadata)
    document.add_heading("Hierarchical validation", level=2)
    add_table(document, hierarchical)
    document.add_heading("K-means seed stability (all pairwise ARIs)", level=2)
    add_table(document, kmeans_stability)
    document.add_heading("Feature redundancy impact", level=2)
    add_table(document, redundancy)
    document.add_heading("Intra-cluster similarity", level=2)
    add_table(document, intra_similarity)
    if not encoding_impact.empty:
        document.add_heading("Categorical encoding sensitivity", level=2)
        add_table(document, encoding_impact)
    if not segment_comparison.empty:
        document.add_heading("Segment comparison summary", level=2)
        add_table(document, segment_comparison)
    elbow_fig = reports_dir / "figures" / "08_elbow_and_silhouette.png"
    if elbow_fig.exists():
        document.add_heading("Elbow and Silhouette validation figure", level=2)
        document.add_picture(str(elbow_fig), width=Inches(6))
    document.add_paragraph(
        "Silhouette separation remains weak. The selected three-cluster K-means "
        "result should be presented as descriptive, not as definitive learner identities."
    )

    document.add_heading("9. Recommendation Evaluation", level=1)
    document.add_paragraph(
        f"The chronological holdout evaluation covered {users_eval:,} eligible learners. "
        "Precision@K is one held-out-course precision; hit rate is reported separately. "
        "category_match_rate reports raw mean category overlap (not lift over baseline)."
    )
    add_table(document, metrics)
    document.add_paragraph(
        f"At cutoff 10, hit rates are: Category-personalized {pers_hit_10:.3f}%, "
        f"Popularity {pop_hit_10:.3f}%, Rating {rating_hit_10:.3f}%, and "
        f"Uniform-random (expected) {rand_hit_10:.3f}%. "
        f"Category-personalized minus Popularity is {diff_pp:+.3f} percentage points "
        f"(95% bootstrap CI {ci_low_pp:+.3f} to {ci_high_pp:+.3f} pp; exact two-sided "
        f"McNemar p={p_value:.3f})."
    )
    document.add_heading("Paired hit-rate uncertainty (cutoff 10)", level=2)
    add_table(document, hit_difference)
    document.add_heading("Repeated calendar temporal splits", level=2)
    add_table(document, temporal_splits)
    if not strategy_comparison.empty:
        document.add_heading("Client-brief hybrid strategy comparison", level=2)
        add_table(document, strategy_comparison)
        document.add_paragraph(
            "Note: engagement_lift_proxy equals category_match_rate minus mean unseen "
            "same-category share (offline proxy only, not measured live engagement lift). "
            "The Full Hybrid row uses full-dataset clusters/profiles and is descriptive only."
        )
    document.add_paragraph(
        f"Across {total_splits} repeated calendar temporal splits at cutoff 10, "
        f"{negative_splits} of {total_splits} showed negative differences for category "
        "personalization versus popularity. Live-outcome evidence is not established."
    )

    document.add_heading("10. Streamlit Application", level=1)
    for screenshot_name in (
        "app_overview.png",
        "app_history.png",
        "app_evidence.png",
    ):
        screenshot = ROOT / "docs" / "screenshots" / screenshot_name
        if screenshot.exists():
            document.add_picture(str(screenshot), width=Inches(6))

    document.add_heading("11. Testing", level=1)
    document.add_paragraph(
        "Run '.\\.venv\\Scripts\\python.exe -m pytest -v' to execute automated tests "
        "covering PII-safe features, OLS learning_depth_index, tie handling, learner IDs, "
        "excluded courses, sparse-history fallback, chronological evaluation, baselines, "
        "paired uncertainty, clustering stability, redundancy impact, and app contracts."
    )

    document.add_heading("12. Limitations", level=1)
    document.add_paragraph(
        "The synthetic dataset offers limited preference structure. Cluster silhouette "
        "is weak, and offline hit-rate differences do not establish real engagement or "
        "completion lift. Single-enrolment learners receive an explicit low-confidence "
        "popularity fallback."
    )

    document.add_heading("13. Deployment", level=1)
    document.add_paragraph(
        "The repository's Streamlit deployment URL is "
        "https://vanshkadia2511-pixel-edupro-course-recommendation-appapp-9pbtht.streamlit.app/. "
        "Verify that the live deployment reflects the latest committed revision after pushing."
    )

    document.add_heading("14. Conclusion", level=1)
    document.add_paragraph(
        "EduPro demonstrates privacy-safe data engineering, transparent segmentation "
        "limitations, and cautious recommendation evaluation. Further value should come "
        "from real learner engagement logs and live A/B testing rather than overstating "
        "weak offline signals."
    )

    output = ROOT / "docs" / "EduPro_Project_Report.docx"
    document.save(output)
    print(f"Saved: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
