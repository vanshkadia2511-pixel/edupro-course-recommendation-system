# Project Decisions

## Phase 1 status

No modelling or seed decisions have been finalised. Existing findings are retained as baseline evidence only.

## Decision 1: Fixed seed

Options:

- **Owner-picked low integer**: simple to remember and explain, but no evidence that it is statistically preferable.
- **Owner-picked large integer**: harder to recall, but visually and mentally distinctive.
- **Seed derived from a chosen meaningful number**: such as a project or course number, but it must still be a valid fixed integer.

Trade-off: no seed has a special statistical benefit. Reproducibility matters more than making a single seed "correct".

Selected: `2026`, matching the project year. The owner chose this so all shuffle tests and randomised runs will be reproducible.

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

Status: Pending owner choice after segmentation and recommender results.
