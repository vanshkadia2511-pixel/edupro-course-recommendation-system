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

Repeat learners were standardized on 24 non-redundant core features and grouped with K-means using seed `2026`. The silhouette score was `0.109` (vs `0.189` with redundant activity-count features retained), indicating weak separation. The clusters are descriptive, not definitive learner identities.

## Recommender

A chronological holdout evaluated 766 eligible learners:

- Uniform-random (expected) at cutoff 10: `19.529%` hit rate
- Rating at cutoff 10: `17.493%` hit rate
- Popularity at cutoff 10: `20.366%` hit rate
- Category-personalized at cutoff 10: `21.671%` hit rate
- Category-personalized precision@10: `0.021671`
- Category-personalized MRR: `0.066263`
- Paired difference: `+1.305 percentage points`
- 95% bootstrap interval: `-2.219` to `+4.961`
- McNemar p-value: `0.529`
- Repeated temporal splits (cutoff 10): 4/4 negative (`-6.364`, `-0.528`, `-1.945`, `-0.785` pp)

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
