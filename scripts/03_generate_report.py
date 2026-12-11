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
            cells[column_number].text = str(value)


def main() -> None:
    document = Document()
    document.add_heading("EduPro Student Segmentation and Personalized Course Recommendation System", 0)
    document.add_paragraph("Project report")

    document.add_heading("1. Overview", level=1)
    document.add_paragraph(
        "EduPro is a privacy-safe analysis and recommendation prototype built from "
        "3,000 learners, 60 courses and 10,000 enrolment transactions."
    )

    document.add_heading("2. Problem and Objectives", level=1)
    document.add_paragraph(
        "The project addresses one-size-fits-all course recommendations and limited "
        "learner-behavior understanding. It audits data quality, creates learner "
        "features, compares segmentation methods and provides confidence-aware recommendations."
    )

    document.add_heading("3. Scope and Implemented Features", level=1)
    document.add_paragraph(
        "The implementation includes PII-safe feature generation, repeat-learner "
        "K-means clustering, hierarchical validation, chronological holdout evaluation, "
        "learner selection, unseen-course recommendations and Streamlit evidence panels."
    )

    document.add_heading("4. Technology Stack", level=1)
    add_table(
        document,
        pd.DataFrame(
            [
                ("Python", "Analysis and application logic"),
                ("pandas", "Data loading and learner aggregation"),
                ("NumPy", "Numerical processing"),
                ("scikit-learn", "Scaling, K-means, hierarchical clustering and PCA"),
                ("SciPy", "Statistical analysis"),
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
        "Streamlit dashboard and submitted reports."
    )

    document.add_heading("6. Data and Privacy", level=1)
    document.add_paragraph(
        "The final data audit found 3,000 users, 60 courses, 10,000 transactions and "
        "no missing values, duplicate records or orphan IDs. Public outputs exclude "
        "names and email addresses."
    )

    document.add_heading("7. Learner Features", level=1)
    document.add_paragraph(
        "Learner features include enrollment count, distinct and category-diverse "
        "courses, average courses per category, enrollment frequency, average and total spend, preferred category "
        "and level, average course rating, category and level shares, and a "
        "beginner-versus-advanced depth ratio."
    )

    document.add_heading("8. Segmentation and Validation", level=1)
    cluster_evaluation = pd.read_csv(ROOT / "reports" / "cluster_evaluation.csv")
    document.add_paragraph(
        "The repeat-learner K-means model was evaluated for k=2 through k=6. "
        "Hierarchical clustering was also calculated for the selected three-cluster "
        "validation case."
    )
    add_table(document, cluster_evaluation)

    hierarchical = pd.read_csv(ROOT / "reports" / "hierarchical_validation.csv")
    intra_similarity = pd.read_csv(ROOT / "reports" / "intra_cluster_similarity.csv")
    add_table(document, hierarchical)
    document.add_heading("Intra-cluster similarity", level=2)
    add_table(document, intra_similarity)
    document.add_paragraph(
        "Silhouette separation remains modest. The selected three-cluster K-means "
        "result should be presented as descriptive, not as definitive learner identities."
    )

    document.add_heading("9. Recommendation Evaluation", level=1)
    metrics = pd.read_csv(ROOT / "reports" / "recommender_evaluation.csv")
    add_table(document, metrics)
    document.add_paragraph(
        "The evaluation uses chronological holdouts for 766 eligible learners. "
        "Precision@K is one held-out-course precision; hit rate is reported separately."
    )
    document.add_paragraph(
        "At cutoff 10, category-personalized hit rate is 22.06% versus 18.67% for "
        "popularity. This is a 3.39 percentage-point improvement, but the absolute "
        "performance remains modest."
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
        "The verified pytest command is '.\\.venv\\Scripts\\python.exe -m pytest -q'. "
        "The current suite covers PII-safe features, learner IDs, excluded courses, "
        "sparse-history fallback and chronological evaluation."
    )

    document.add_heading("12. Limitations", level=1)
    document.add_paragraph(
        "The data offers limited preference structure. The cluster silhouette score "
        "is weak, and offline hit-rate improvements do not establish real engagement "
        "or completion lift. Single-enrollment learners receive an explicit low-confidence "
        "popularity fallback."
    )

    document.add_heading("13. Deployment", level=1)
    document.add_paragraph(
        "The application is publicly deployed at "
        "https://vanshkadia2511-pixel-edupro-course-recommendation-appapp-9pbtht.streamlit.app/"
        " and was verified to render the learner and recommendation workflow."
    )

    document.add_heading("14. Conclusion", level=1)
    document.add_paragraph(
        "EduPro demonstrates privacy-safe data engineering, transparent segmentation "
        "limitations and cautious recommendation evaluation. Further value should come "
        "from stronger cluster-aware personalization and live outcome evidence, not "
        "from overstating the weak offline signal."
    )

    output = ROOT / "docs" / "EduPro_Project_Report.docx"
    document.save(output)
    print(f"Saved: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
