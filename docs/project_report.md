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
- Course-level catalogue labels displayed beside recommendations, without validated prerequisites or progression.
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

Repeat learner features (24 non-redundant core columns; exact duplicate `advanced_share` and redundant activity counts `distinct_courses`, `category_diversity`, and `average_courses_per_category` excluded) were standardized and grouped with fixed seed `2026`. The resulting three-cluster model had a silhouette score of `0.109` (Calinski-Harabasz `133.73`, Davies-Bouldin `2.91`), indicating weak separation. Agglomerative validation at `k=3` produced `0.101`, and K-means seed stability across 5 seeds (10 pairwise comparisons) averaged ARI `0.991` (min `0.977`). For transparency, `reports/clustering_redundancy_impact.csv` retains the 27-feature comparison showing that including redundant activity counts inflates silhouette from `0.109` to `0.189` (`ARI = 0.970`). The clusters are labelled via `segment_status` (`repeat_assigned` vs `insufficient_history`) and presented as descriptive groups, not reliable learner identities.

The chronological evaluator held out the latest eligible enrolment and used only earlier events for history and popularity.

The saved 766-user holdout report contains (cutoff 10):

- `Uniform-random (expected)` hit rate: `19.529%` (hit@5 `9.764%`, MRR@10 `0.057200`).
- `Rating` hit rate: `17.493%` (hit@5 `9.008%`, MRR@10 `0.050777`).
- `Popularity` hit rate: `20.366%` (hit@5 `11.358%`, MRR@10 `0.059734`).
- `Category-personalized` hit rate: `21.671%` (hit@5 `10.574%`, precision@10 `0.021671`, MRR@10 `0.066263`).

The latest-holdout paired difference (`Category-personalized` minus `Popularity` at cutoff 10) was `+1.305 percentage points`. The 95% bootstrap interval was `-2.219` to `+4.961` pp, and the exact two-sided McNemar p-value was `0.529` (`107` vs `97` discordant hits).

Repeated calendar temporal splits at cutoff 10 were negative on all 4 splits (`-6.364`, `-0.528`, `-1.945`, and `-0.785` percentage points across March, June, September, and December 2025). `category_match_rate` replaces `category_match_lift_proxy` and measures raw mean category overlap, not lift over baseline.

These are offline predictive values, not real-world outcome guarantees.

The saved 766-user holdout evaluates category-personalized ranking against popularity, rating, and uniform-random baselines. It does not validate the app's optional cluster-specific popularity or 20-similar-learner ranking components (which the Streamlit app does not invoke).

The following claim remains unverified:

- Live learner engagement or completion lift.

## 10. Screenshots

The uncropped screenshots below are captured from the live Streamlit Cloud deployment (light mode, `1440px` wide, commit `a2e309d`).

![Recommendations and paths tab](screenshots/app_overview.png)

![Learning history tab](screenshots/app_history.png)

![Segments and comparison tab](screenshots/app_segments.png)

![Offline model evidence tab](screenshots/app_evidence.png)

## 11. Testing

Automated tests cover PII-free feature output, learner IDs, excluded courses, sparse-history fallback and chronological evaluation.

The verified test command was:

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -v
```

The automated verification suite passes 31 tests across features (including OLS `learning_depth_index`, strict date parsing, and tie handling), modeling, recommendation edge cases, baselines, uncertainty, temporal splits, clustering stability, redundancy impact, cluster metadata, and app contracts. `ruff check app src scripts tests` passes with zero issues.

The app was also verified via Streamlit `AppTest` (0 exceptions, 0 deprecation warnings) and live HTTP readiness returned `200 ok` at `http://127.0.0.1:8501`.

## 12. Limitations

- Learner choices show limited preference structure (`seed=2026`, 500 shuffle reps).
- Clustering separation is weak (`0.109` on 24 non-redundant core features).
- The category-personalized model provides only a non-significant cutoff-10 difference over popularity (`p = 0.529`) and was negative on 4/4 calendar temporal splits.
- One-enrolment users receive popularity only and receive an explicit low-confidence warning.
- `pip-audit` flags 1 upstream unfixed transitive CVE (`pillow 13.0.0`, `CVE-2026-137940`, `ImageMath` `INT32_MIN / -1` divide overflow; not reachable in EduPro because no image uploads or `ImageMath` calls exist).
- The app is not a real-time production system and has no database or authentication.

## 13. Deployment

The repository's Streamlit deployment URL is https://vanshkadia2511-pixel-edupro-course-recommendation-appapp-9pbtht.streamlit.app/. Verified live on `2026-12-25` (serving commit `a2e309d`): all 4 tabs render cleanly with zero exceptions in both light and emulated dark modes, with zero metric truncation (`labelTrunc: false`, `valueTrunc: false` across all 12 metrics).

No credentials or environment variables are required.

## 14. Submission checklist

| Deliverable | Status |
|---|---|
| GitHub repository | Public (`origin/master` at `a2e309d`) |
| Project README | Complete and synced |
| Project report | Complete as public Markdown + dynamically generated DOCX |
| Public deployment | Verified live (`2026-12-25`, commit `a2e309d`, light & emulated dark mode verified) |
| Video A: deployed project demo | Complete — [demonstration.mp4](https://drive.google.com/file/d/1UqY7R7NssJFinjP1OpUnZcTi5VEAbfgl/view?usp=drive_link) (public access verified logged-out `2026-12-25`) |
| Video B: Unified Mentor experience | Complete — [Feedback.mp4](https://drive.google.com/file/d/1pWQXUzlPkfSkHhwy-g4Vd5TRAII5JSQl/view?usp=drive_link) (public access & play button verified logged-out `2026-12-25`) |

## 15. AI and authorship

Built with AI assistance; all decisions reviewed by me.
