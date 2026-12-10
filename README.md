# EduPro Student Course Recommendation System

EduPro is a PII-safe educational analytics project that combines learner segmentation with confidence-aware course recommendations.

Public repository: https://github.com/vanshkadia2511-pixel/edupro-course-recommendation-system

## Project highlights

- Audited 3,000 learner records and transaction data.
- Removed names, email addresses, and teacher data from learner modelling.
- Generated PII-free learner features and repeat-learner clusters.
- Built a category-personalized recommender with a popularity fallback for sparse histories.
- Evaluated recommendations with chronological holdouts, hit rate, and mean reciprocal rank.

## Streamlit app

The app lets you:

- Select a learner by ID without displaying personal identifiers.
- View enrolment history.
- Generate 3 to 10 unseen course recommendations.
- Understand recommendation confidence.
- Inspect clustering and offline recommender evidence.

Start the app:

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app/app.py --server.headless true --server.port 8501
```

Open `http://localhost:8501`.

## Setup

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

The project is designed to use the fixed reproducibility seed `2026`.

## Test

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
```

## Reproduce modelling outputs

```powershell
& '.\.venv\Scripts\python.exe' scripts/02_final_audit.py
& '.\.venv\Scripts\python.exe' src/features.py
& '.\.venv\Scripts\python.exe' src/modeling.py
& '.\.venv\Scripts\python.exe' src/recommender.py
```

## Results

The repeat-learner clustering result has a silhouette score of approximately `0.169`, so cluster separation is weak and should not be presented as a strong learner taxonomy.

In chronological holdout evaluation across 766 eligible learners, the category-personalized recommender achieved:

- `10.57%` hit rate at cutoff 5.
- `21.67%` hit rate at cutoff 10.

These figures are offline predictive evidence, not guarantees of individual learner outcomes.

## Repository structure

- `app/`: Streamlit application.
- `src/`: Feature engineering, clustering, and recommender code.
- `scripts/`: Data audit scripts.
- `tests/`: Feature and recommender tests.
- `data/processed/`: PII-free processed data.
- `reports/`: Evaluation metrics and profiles.
- `docs/`: Project decisions and status records.

## Responsible use

The app uses learner IDs, age, gender, and course history but does not display names or email addresses. Recommendations are advisory and include explicit low-confidence fallback messaging for learners with sparse histories.
