# EduPro data layout

## Raw data

- `raw/Users.csv`: PII-free learner identifiers, age and gender.
- `raw/Courses.csv`: course identifiers, names, categories, types, levels, prices, durations and ratings.
- `raw/Transactions.csv`: learner enrolment transactions, course identifiers, dates, amounts and teacher identifiers.
- `raw/Teachers.csv`: anonymized teacher identifiers and non-identifying category/experience/rating fields.

## Processed data

- `processed/Users.csv`: PII-free learner table used for app context.
- `processed/learner_features.csv`: PII-free model features for all 3,000 learners.
- `processed/learner_clusters.csv`: repeat-learner cluster assignments; `-1` means insufficient repeat history.

## Database

No database is used. The project stores and reads CSV files only. The Streamlit app reads the repository files directly and does not require credentials.

## Privacy

Names and email addresses are not stored in the public `data/` directory. Teacher names are excluded from the public raw table. The files in ignored `datasets/` are local source exports and are not required to run the project.
