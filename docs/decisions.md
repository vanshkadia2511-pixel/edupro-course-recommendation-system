# Project Decisions

## Current status

All core modelling, seed, and narrative decisions are finalized and implemented in the regenerated pipeline (`scripts/00_reproduce.py`).

## Decision 1: Fixed seed

Options:

- **Owner-picked low integer**: simple to remember and explain, but no evidence that it is statistically preferable.
- **Owner-picked large integer**: harder to recall, but visually and mentally distinctive.
- **Seed derived from a chosen meaningful number**: such as a project or course number, but it must still be a valid fixed integer.

Trade-off: no seed has a special statistical benefit. Reproducibility matters more than making a single seed "correct".

Selected: `2026`, matching the project year. Applied consistently across `scripts/02_eda.py`, `src/modeling.py`, `src/recommender.py`, and `app/app.py` PCA projection.

## Decision 2: Scope of the existing light/power comparison

Options:

- **EDA-only tier**: keeps useful revenue and activity findings without claiming it defines learner segments.
- **Remove tier entirely**: simpler and avoids confusion, but loses the strongest project-specific revenue concentration finding.
- **Keep tier as a descriptive revenue layer**: use it beside learned segments, but clearly label it as separate.

Trade-off: the tier has a two-hump distribution, but it is not intended as the target for learning.

Selected direction: EDA-only, with later reassessment only if the learned segments prove to align naturally.

## Decision 3: Project narrative emphasis

Options:

- **Near-random behaviour as main finding**: technically cautious and distinctive, but may feel less like a recommendation project.
- **Confidence-aware recommendations**: useful for single-enrolment learners, but depends on clear offline evaluation.
- **Segment and revenue dashboard**: highly visible, but must not overstate weak cluster separation.

Trade-off: a strong public app and a defensible paper should show both evidence quality and practical use rather than one-sided success.

Status: Implemented — narrative emphasizes **honest weak-signal evidence and confidence-aware recommendations** (showing `Uniform-random`, `Rating`, `Popularity`, and `Category-personalized` baselines, non-redundant clustering silhouette `0.109`, paired CI, McNemar `p = 0.529`, and 4/4 negative temporal splits) alongside EDA-only revenue concentration (`62.2%` from 454 power learners).
