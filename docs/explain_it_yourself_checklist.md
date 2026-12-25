# Explain-It-Yourself Checklist

Mark each item honestly: Understand completely, Need practice, Need explanation, or Not verified.

## Data

- [ ] 3,000 learners and important user columns
- [ ] 60 courses and important course columns
- [ ] 10,000 transactions and important transaction columns
- [ ] Missing values, duplicates and orphan IDs
- [ ] PII exclusions
- [ ] Synthetic-data limitation

## Features

- [ ] Activity count and activity span
- [ ] Average and total spend
- [ ] Paid share and level shares (`advanced_share` removed as duplicate)
- [ ] Category and level shares
- [ ] Preferred category and level
- [ ] Chronological learning-depth calculation
- [ ] Feature scaling
- [ ] Correlation and redundancy

## Clustering

- [ ] Repeat-learner filter
- [ ] K-means objective
- [ ] Standardization
- [ ] Elbow and inertia
- [ ] Silhouette score
- [ ] Hierarchical comparison
- [ ] GMM comparison
- [ ] DBSCAN limitation
- [ ] Stability and cluster metadata
- [ ] Why `k=3` was retained

## Recommender

- [ ] Seen-course exclusion
- [ ] Sparse-history fallback
- [ ] Category preference
- [ ] Popularity normalization
- [ ] Confidence labels
- [ ] Chronological holdout
- [ ] Precision@K
- [ ] Hit rate
- [ ] MRR
- [ ] Paired bootstrap and p-value
- [ ] Temporal split limitation

## Application

- [ ] Streamlit data loading
- [ ] Learner selection
- [ ] Sparse and repeat states
- [ ] Learning history
- [ ] Segment evidence
- [ ] Offline holdout evidence
- [ ] Missing-data fallbacks
- [ ] PCA caveats

## Ownership

- [ ] Real repository decisions
- [ ] Known limitations
- [ ] No invented experiences
- [ ] Reproducible commands
- [ ] License-less repository status
- [ ] Private data boundaries
- [ ] Future improvements
