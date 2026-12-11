# EduPro Presentation Cheat Sheet

## 60-second overview

EduPro is a privacy-safe analysis of 10,000 course transactions from 3,000 learners. The project audits data quality, studies weak preference signals, creates repeat-learner clusters, and provides confidence-aware course recommendations through Streamlit.

## Data summary

- 3,000 users
- 60 courses
- 10,000 transactions
- 1,620 one-enrolment users
- 1,380 repeat learners
- No missing values, duplicates, orphan IDs or unparseable dates
- Names and email addresses excluded from outputs

## Key finding

Learner choices look mostly near-random. Shuffle tests were close to random for category diversity and top-category share. Pair co-occurrence was below the random baseline, and enrolment level showed no progression signal.

## Segmentation

Repeat learners were standardized and grouped with K-means using seed `2026`. The silhouette score was approximately `0.195`, indicating weak separation. The clusters are descriptive, not definitive learner identities.

## Recommender

A chronological holdout evaluated 766 eligible learners:

- Popularity at cutoff 10: `18.67%` hit rate
- Category-personalized at cutoff 10: `22.06%` hit rate
- Category-personalized precision@10: `0.0221`
- Category-personalized MRR: `0.063`

For learners with fewer than two enrolments, the app uses popularity and labels results low confidence.

## Privacy

The app uses `UserID`, age and gender only for display context. Names and email addresses remain excluded. Cluster and recommendation outputs contain no PII.

## Responsible claim

Do not claim that EduPro perfectly predicts learner interests or that the clusters identify real learner personalities. Present the result as a cautious, evidence-aware recommendation prototype.

## Demo flow

1. Open the Streamlit app.
2. Select a learner ID.
3. Explain the cluster or sparse-history confidence state.
4. Show recommendations and the excluded-course rule.
5. Open Learning history.
6. Open Model evidence and report the 766-learner holdout result.

## Likely questions

**Why exclude PII?** It is unnecessary for the analytical task and avoids public exposure of personal information.

**Why weak clusters?** The data has limited preference structure and many sparse histories.

**Why keep popularity?** It is a transparent fallback for learners with insufficient history.

**Why 2026 as the seed?** It is fixed for reproducibility and was selected for the project year.

**What is the strongest result?** Revenue concentration and the honest documentation of weak preference signal are stronger than the clustering result.
