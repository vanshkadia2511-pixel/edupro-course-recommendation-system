# 25 Viva Questions

1. **Why did you build EduPro?**
   To audit course-platform data and demonstrate a privacy-safe, confidence-aware course recommendation prototype.
   Evidence: [README.md](../README.md)

2. **What is the dataset size?**
   3,000 users, 60 courses, 10,000 transactions and 60 anonymized teacher records.

3. **What was cleaned?**
   Public audit processing confirmed no missing values, duplicate rows, orphan IDs or unparseable dates.

4. **Why remove names and emails?**
   They are not needed for recommendation logic and create avoidable privacy risk.

5. **Why remove teacher fields from learner features?**
   Teacher attributes do not describe learner preference for the required segmentation task.

6. **What does one transaction represent?**
   A learner-course enrolment event with date and amount.

7. **Why are repeat learners segmented?**
   Learners with at least two enrolments provide more usable preference evidence.

8. **How many learners are repeat learners?**
   1,380 out of 3,000.

9. **What is enrollment frequency?**
   Enrolments per 30-day interval, with spans under 30 days normalized to a one-month baseline.

10. **What is learning depth index?**
    The OLS linear slope of chronological course-level scores (Beginner 0, Intermediate 1, Advanced 2) across enrolment order, so intermediate courses contribute instead of telescoping to `(last - first) / (n - 1)`.

11. **Why standardize features?**
    K-means uses distance, so numerical variables need comparable scales.

12. **Why K-means?**
    It is a transparent, interpretable and computationally practical baseline for standardized numerical features.

13. **Why not DBSCAN?**
    It produced only noise or one cluster in the standardized data.

14. **Why compare hierarchical and GMM models?**
    To test whether an alternative structure or probabilistic geometry performed better.

15. **How was `k=3` justified?**
    It is interpretable and stable, while higher silhouette values at `k=4` or `k=5` did not establish better practical segments.

16. **What is silhouette score?**
    Cohesion to a learner's cluster compared with distance to the nearest neighboring cluster.

17. **What is the current silhouette?**
    `0.109` on the 24 non-redundant core features (Agglomerative `0.101`), indicating weak separation. Retaining the 3 redundant activity-count features inflates silhouette to `0.189` (ARI `0.970`).

18. **How are cluster names avoided?**
    Clusters are described by learner counts, enrolments and spend rather than personality labels.

19. **How are seen courses excluded?**
    Candidate courses are filtered against the learner's full known history.

20. **How is sparse history handled?**
    Learners with fewer than two enrolments receive popularity ranking labeled low confidence.

21. **How is the chronological holdout built?**
    The latest eligible enrolment is held out and earlier events determine history and popularity.

22. **What is hit rate?**
    The proportion of learners for whom the held-out course appears in the ranked list.

23. **What is precision@K?**
    One held-out-course hit divided by the cutoff and averaged across learners.

24. **What is MRR?**
    The mean reciprocal rank of the held-out course, with a missing course contributing zero.

25. **What are the main limitations?**
    Sparse/synthetic data, weak cluster separation, no live outcomes, no validated app-level significance and no prerequisites.
