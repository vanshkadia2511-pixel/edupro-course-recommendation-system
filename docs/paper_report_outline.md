# EduPro Project Report Outline

## 1. Introduction

- Define the educational recommendation problem.
- State the project focus: privacy-safe analysis, segmentation, and cautious recommendations.
- Explain why sparse learning histories are a core limitation.

## 2. Data and integrity

- Describe the 3,000 users, 60 courses, 10,000 transactions and 60 teachers.
- Report integrity checks: missing values, duplicates, orphan IDs and date validity.
- Document PII removal and the PII-free processed data contract.
- Discuss synthetic data limitations and catalogue anomalies.

## 3. Exploratory analysis

- Enrolment distribution and the 1,620 single-enrolment learners.
- Category and course-level distributions.
- Revenue concentration among 454 high-activity learners.
- Demographic comparisons and the lack of age/gender differences.
- Rating, popularity and payment patterns.

## 4. Preference evidence

- Explain the shuffle-test protocol and fixed seed `2026`.
- Report category diversity, top-category share, top-level share and pair structure.
- Distinguish descriptive EDA tier comparisons from learned learner segments.

## 5. Segmentation

- Describe PII-free learner features.
- Explain repeat-learner filtering and standardized K-means inputs.
- Report the three-cluster profile and silhouette score `0.109` (24 non-redundant core features; redundancy comparison `0.189` full vs `0.109` core), plus hierarchical validation (`0.101`), seed stability (mean ARI `0.991`), and k=2–6 comparisons.
- State that the clusters are weak and should not be interpreted as definitive identities.

## 6. Recommender

- Define the uniform-random (expected), rating, popularity, and category-personalized baselines.
- Explain chronological holdout construction and seen-course exclusion.
- Report 766 eligible learners, hit rate and MRR at cutoffs 5 and 10.
- Explain the low-confidence path for sparse histories.

## 7. Application

- Describe the Streamlit workflow.
- Explain which fields are shown and which PII fields are never loaded into public outputs.
- Include representative screenshots of recommendations, history and evidence tabs.

## 8. Limitations

- Near-random preference signal.
- Weak cluster separation.
- Sparse histories for 54% of learners.
- Synthetic data and limited behavioural context.
- Offline metrics do not establish real educational outcomes.

## 9. Ethical use and privacy

- PII exclusion.
- Honest confidence labels.
- Avoidance of demographic profiling.
- Human oversight for sensitive educational decisions.

## 10. Conclusion

- Summarize the strongest defensible contribution: a reproducible, privacy-safe, confidence-aware recommendation prototype.
- State that personalization remains modest and evidence quality is the main scientific finding.
