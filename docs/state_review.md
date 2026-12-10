# Phase 1: State Review

## Existing project state

- Existing audit script: `01_data_audit.py`
- Existing EDA script: `02_eda.py`
- Existing audit report: `data_audit_report.txt`
- Existing EDA report: `eda_summary.txt`
- Existing CSV inputs remain at the workspace root for now.
- Existing figures: `01_enrolments_per_user.png`, `02_category_by_tier.png`, `03_level_type_by_tier.png`, `04_paid_share.png`, `05_rating_vs_popularity.png`, `06_demographics.png`, `07_monthly.png`

## Accepted, modified, replaced, and rejected log

| Item | Decision | Reason |
|---|---|---|
| `01_data_audit.py` | Modified | Keep the audit checks, but move data inputs to `data/raw/`, save reports under `reports/`, and make PII exclusion explicit. |
| `data_audit_report.txt` | Accepted for baseline | It matches the brief's audit findings and is useful evidence until the final audit is rerun in the new layout. |
| `02_eda.py` | Modified | Keep its core comparisons, then replace the stock seed, add more shuffle repetitions, effect sizes and correction, and fix figure legends. |
| `eda_summary.txt` | Accepted for baseline | Keep the reported values as an interim record, but rerun before Phase 3 final conclusions. |
| Existing figures 01-07 | Modified | Preserve as baseline, redraw weak/mislabelled figures, and regenerate every final figure from code. |
| Light/power split | Rejected as a modelling target | It is based on enrolment count and the brief says not to use it as the clustering target. It may remain only as an EDA comparison. |
| `random_state=42` in existing shuffle test | Replaced | The owner must choose a fixed project seed and it must be recorded in `README.md` and `docs/decisions.md`. |
| Teacher fields | Rejected for modelling | The brief excludes teachers. |
| `UserName` and `Email` | Rejected from modelling, app, reports and git | These fields are PII and must not appear in outputs. |
| Existing weak `p=0.0478` result | Rejected as evidence | It is not sufficient without correction and an effect size. |

## Phase 1 findings

- The existing audit reports 3,000 users, 60 courses, 10,000 transactions and no missing values, duplicate rows or orphan IDs.
- It reports 1,620 single-enrolment users and 1,380 users with at least two enrolments.
- Existing EDA indicates mostly weak preference signal: shuffle category diversity z=-1.4, top-category z=+1.1 and top-level z=+2.5; the pair-co-occurrence result z=-2.9 is not strong positive pair structure.
- Power users are 454 users (15.1%) and account for 62.2% of reported revenue.
- The existing scripts use the workspace root and an old data layout, while the final structure requires `data/raw/` and PII-free outputs.

## Phase 1 decisions pending owner choice

1. Select a fixed seed for reproducible shuffles and modelling.
2. Confirm the preferred cluster naming style after real segment profiles exist.
3. Choose which app emphasis to use from the evidence: depth/revenue segments, recommendation confidence, or honest near-random findings.

## Owner check-in

Ask the owner to answer these after reading the review:

1. Why are PII columns and teachers not used here?
2. What does the 1,620 single-enrolment result mean for segmentation and recommendation confidence?
3. Which existing weakness is most important to keep honest in the final paper: random-like choices or weak recommender performance?

## Phase 2 verified audit

- Raw files were copied to `data/raw/` with canonical names.
- The rerun found 3,000 users, 60 courses, 10,000 transactions and 60 teachers.
- Missing values, duplicate rows and orphan IDs are zero.
- The date range is 2025-01-01 to 2025-12-30 and all transaction dates parse.
- There are 1,620 single-enrolment users, 926 users with 2-4 enrolments, 454 users with 9-16 enrolments and no users with 5-8 enrolments.
- The processed user table contains only `UserID`, `Age` and `Gender`; `UserName` and `Email` remain in ignored raw data only.
- Teacher expertise matches course category on 41.1% of transactions.
