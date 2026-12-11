# EduPro Student Course Recommendation System

EduPro is a PII-safe student course analytics and recommendation project. It audits 10,000 course transactions, creates repeat-learner clusters, and offers confidence-aware course recommendations through a Streamlit app.

The project solves the problem of demonstrating useful course recommendations while an enrolment history is sparse and much of the learner preference signal is weak. It keeps personal identifiers out of processed data and clearly separates descriptive clustering from individual learner prediction.

## Implemented features

- Audits data quality, missing values, duplicate records and orphan IDs.
- Produces PII-free learner features and repeat-learner clusters.
- Recommends three to ten unseen courses.
- Uses category history for repeat learners and popularity fallback for sparse histories.
- Labels sparse-history recommendations as low confidence.
- Displays learner age and gender context without names or email addresses.
- Provides chronological holdout metrics and saved evaluation outputs.

## Technology stack

- **Python 3.14**: runs the analysis, modelling and app code.
- **pandas**: loads and joins CSV data.
- **NumPy**: supports numerical feature processing.
- **scikit-learn**: standardizes features and builds K-means clusters.
- **SciPy**: supports the audit and statistical analysis.
- **Matplotlib**: creates saved EDA and model figures.
- **Streamlit**: provides the interactive web app.
- **pytest**: runs focused automated tests.

## Folder map

- `app/`: Streamlit application.
- `data/raw/`: public raw CSV inputs without names or emails.
- `data/processed/`: PII-free processed outputs.
- `src/`: feature engineering, clustering and recommender code.
- `scripts/`: data audit and reproduction scripts.
- `tests/`: feature and recommender tests.
- `reports/`: metrics, profiles and saved figures.
- `docs/`: project report, screenshots and project notes.
- `.streamlit/`: Streamlit server settings.

## Installation

The project was verified with the included `.venv` on Windows.

```powershell
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

## Running the app

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app/app.py --server.headless true --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`.

## Running tests

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
```

## Reproducing reports

```powershell
& '.\.venv\Scripts\python.exe' scripts/02_final_audit.py
& '.\.venv\Scripts\python.exe' src/features.py
& '.\.venv\Scripts\python.exe' src/modeling.py
& '.\.venv\Scripts\python.exe' src/recommender.py
```

## Environment variables and data

No environment variables are required. `.env.example` documents this explicitly.

The project uses CSV files and has no database. See [data/README.md](data/README.md) for file definitions.

## Demo access

No credentials are required. Select a learner ID in the app, choose three to ten recommendations, open Learning history, and open Model evidence.

Public deployment: Not yet publicly available. Streamlit Community Cloud authorization is required before the URL can be verified.

## Real results

- The repeat-learner K-means silhouette score is approximately `0.195`, so the three-cluster result is weak and descriptive.
- Chronological holdout evaluation covered 766 eligible learners.
- Category-personalized recommendations achieved `22.06%` hit rate at cutoff 10, compared with `18.67%` for popularity.
- The category-personalized precision@10 was `0.0221` and mean reciprocal rank was `0.063`.

## Limitations

- The preference signal is weak and close to random in several analyses.
- Cluster labels are not reliable learner identities.
- Offline hit-rate results are not guarantees of real learner outcomes.
- The app has no database, authentication or live production tracking.
- Public deployment and both submission videos are not complete until their URLs have been added and independently verified.

## Responsible use

Recommendations are advisory. Sparse histories are explicitly labeled low confidence. Names and email addresses are excluded from public app and processed outputs.

## Author

Vansh Kadia

Built with AI assistance; all decisions reviewed by me.
