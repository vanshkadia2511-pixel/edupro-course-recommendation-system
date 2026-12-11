# EduPro Executive Summary

## Project purpose

EduPro analyses a synthetic 3,000-learner online course platform to understand learner activity, test whether enrolment behaviour shows meaningful preference structure, and provide transparent course recommendations.

The project prioritises privacy and evidence quality. Learner names and email addresses are excluded from every processed output and from the Streamlit app.

## Dataset and quality

The final audit found:

- 3,000 users, 60 courses and 10,000 transactions.
- No missing values, duplicate rows, orphan IDs or unparseable transaction dates.
- 1,620 learners with exactly one enrolment and 1,380 with at least two.
- No repeat learner-course pairs.
- All raw PII fields excluded from final modelling and public outputs.

## Main findings

Learner behaviour shows limited preference structure. Shuffle tests for repeat learners found category diversity and top-category share close to random, while top-level share was a small positive departure. Pair co-occurrence showed less spread than randomised behaviour. There was no clear relationship between course-level progression and enrolment order.

Demographic variables do not explain the light/power tier distinction: age and gender distributions are nearly identical. The 454 high-activity learners account for 62.2% of recorded revenue, but revenue concentration should not be interpreted as evidence of distinct learning preferences.

A repeat-learner K-means model produced three groups, with silhouette separation approximately `0.195`. The clusters are therefore descriptive rather than strong, validated learner segments.

## Recommendation findings

The recommender compares category-personalized rankings with a global popularity baseline using chronological holdout events for 766 eligible learners.

- Popularity hit rate: 18.67% at cutoff 10.
- Category-personalized hit rate: 22.06% at cutoff 10.
- Category-personalized precision@10: 0.0221.
- Category-personalized MRR: 0.063.
- Learners with fewer than two enrolments receive a popularity fallback labelled low confidence.

The category-personalized model provides a modest improvement over popularity, but the gain is small and the data offers limited basis for individual preference claims.

## Practical output

The Streamlit app provides:

- PII-free learner selection.
- Enrolment history.
- Three to ten unseen course recommendations.
- Explicit low-confidence messaging for sparse histories.
- A summary of clustering and holdout evidence.

## Conclusion

EduPro demonstrates useful privacy-safe data engineering and a cautious recommendation workflow. It also shows why weak and sparse learner preference data should not be disguised with a polished model. The strongest current recommendation is popularity or category history with clear confidence communication, not a claim that the clusters are reliable learner identities.
