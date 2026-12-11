# EduPro Student Course Recommendation System

## 1. Overview

EduPro is a privacy-safe student course analytics project built with Python and Streamlit. It audits a synthetic course-platform dataset, measures weak learner preference signals, creates descriptive learner clusters, and provides course recommendations with clear confidence labels.

Public GitHub repository: https://github.com/vanshkadia2511-pixel/edupro-course-recommendation-system

## 2. Problem

Learner course histories are sparse: 1,620 of 3,000 users have exactly one enrolment, while 1,380 have repeat enrolments. A recommendation system must therefore avoid presenting popularity fallback as a strong personal prediction. The project addresses this by excluding PII, excluding already-taken courses, using category history when available and labeling sparse histories as low confidence.

## 3. Objectives

- Verify data quality and document exclusions.
- Measure whether learner choices show usable preference structure.
- Build PII-free learner features and a descriptive clustering model.
- Compare category-personalized recommendations with popularity.
- Present results through an auditable Streamlit interface.
- Communicate limitations rather than overstate weak evidence.

## 4. Scope

The implementation includes data audit, EDA outputs, repeat-learner clustering, offline chronological recommender evaluation and a local Streamlit app. It does not include real-time learner tracking, authentication, a database, model retraining from live data or calibrated probability estimates.

No database is used. Data is stored in CSV files under `data/`.

## 5. Implemented features

- PII-free learner selection by `UserID`.
- Age and gender display context.
- Repeat-learner cluster display; `-1` indicates fewer than two enrolments.
- Unseen-course recommendations with a limit from three to ten.
- Low-confidence popularity fallback for learners with fewer than two enrolments.
- Provisional category-personalized ranking for repeat learners.
- Learning history tab with course name, category, level and transaction date.
- Suggested learning-path sequence based on Beginner, Intermediate and Advanced recommendations.
- Offline model evidence tab with saved holdout metrics.

## 6. Technology stack

| Technology | Purpose |
|---|---|
| Python | Runs analysis, feature generation, modelling and app code |
| pandas | Loads, joins and filters CSV records |
| NumPy | Supports numerical feature processing |
| scikit-learn | Standardizes features and builds K-means clusters |
| SciPy | Supports statistical audit and EDA operations |
| Matplotlib | Creates saved EDA and comparison figures |
| Streamlit | Provides the interactive application |
| pytest | Runs automated feature and recommender tests |

## 7. Architecture

```text
CSV raw data
  -> audit scripts
  -> PII-free processed tables
  -> feature engineering
  -> K-means segmentation
  -> chronological recommender evaluation
  -> Streamlit app
```

### Workflow diagram

```mermaid
flowchart LR
    A[Raw CSV files] --> B[Data audit]
    B --> C[PII-free processed data]
    C --> D[Feature engineering]
    D --> E[K-means clustering]
    C --> F[Transaction history]
    F --> G[Chronological holdouts]
    G --> H[Popularity vs category ranking]
    E --> I[Streamlit app]
    H --> I
    C --> I
```

## 8. Data and database design

The final audit found 3,000 users, 60 courses, 10,000 transactions and 60 teacher records. Missing values, duplicate rows and orphan IDs were zero. Transaction dates were parsed for 2025-01-01 to 2025-12-30.

The public learner table contains only `UserID`, `Age` and `Gender`. `UserName` and `Email` are not in public processed outputs. Teacher names are not used in modelling or app output.

Database design is not applicable: data is stored in CSV files, with no database server or credentials.

## 9. Segmentation and recommender results

Repeat learner features were standardized and grouped with fixed seed `2026`. The resulting three-cluster model had a silhouette score of approximately `0.195`, indicating weak separation. Hierarchical validation at k=3 produced a silhouette score of approximately `0.175`. Cluster inertia and silhouette values were also saved for k=2 through k=6. The clusters are presented as descriptive groups, not reliable learner identities.

The chronological evaluator held out the latest eligible enrolment and used only earlier events for history and popularity.

The saved 766-user holdout report contains:

- Popularity hit rate at cutoff 5: `9.53%`.
- Popularity hit rate at cutoff 10: `18.67%`.
- Category-personalized hit rate at cutoff 5: `9.79%`.
- Category-personalized hit rate at cutoff 10: `22.06%`.
- Category-personalized precision@10: `0.0221`.
- Category-personalized mean reciprocal rank at cutoff 10: `0.063`.

These are offline predictive values, not real-world outcome guarantees.

## 10. Screenshots

The screenshots below are from the running Streamlit app.

![Recommendations and confidence state](screenshots/app_overview.png)

![Learning history tab](screenshots/app_history.png)

![Offline model evidence tab](screenshots/app_evidence.png)

## 11. Testing

Automated tests cover PII-free feature output, learner IDs, excluded courses, sparse-history fallback and chronological evaluation.

The verified test command was:

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
```

The verified result was `7 passed`.

The app was also started locally and HTTP readiness returned `200` at `http://127.0.0.1:8501`.

## 12. Limitations

- Learner choices show limited preference structure.
- Clustering separation is weak.
- The category-personalized model provides only a modest cutoff-10 improvement over popularity.
- One-enrolment users receive popularity only and receive an explicit low-confidence warning.
- The app is not a real-time production system and has no database or authentication.
- Public deployment remains to be verified with an external Streamlit Community Cloud URL.

## 13. Deployment

The app is publicly deployed at https://vanshkadia2511-pixel-edupro-course-recommendation-appapp-9pbtht.streamlit.app/ and is independently accessible without authentication. It was verified with HTTP `200` and the deployed interface rendered the learner selection and recommendation workflow.

No credentials or environment variables are required.

## 14. Submission checklist

| Deliverable | Status |
|---|---|
| GitHub repository | Public; complete |
| Project README | Complete |
| Project report | Complete as public Markdown |
| Public deployment | Complete |
| Video A: deployed project demo | Not Started |
| Video B: Unified Mentor experience | Not Started |

## 15. AI and authorship

Built with AI assistance; all decisions reviewed by me.
