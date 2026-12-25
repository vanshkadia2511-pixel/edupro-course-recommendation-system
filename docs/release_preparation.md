# Release and Viva Preparation

## Repository release checklist

- [x] Repository remains license-less unless the owner explicitly selects a license.
- [x] `datasets/` remains ignored and private.
- [x] `.env` remains absent.
- [x] Public raw data contains no names or emails.
- [x] Test suite passes (`31` passed on Python 3.12 `.venv`, Ruff clean).
- [x] Word report is regenerated dynamically from saved CSVs.
- [x] Stale metrics have been removed and synced across docs.
- [x] Dependency audit run (`pip-audit`: 1 upstream unfixed transitive CVE in `pillow 13.0.0`, `CVE-2026-137940`, unreachable in EduPro).
- [x] CI workflow added (`.github/workflows/ci.yml`) and runtime/dev dependencies split.
- [ ] Local changes committed and pushed to `origin/master` (owner action).
- [ ] Public deployment URL and Streamlit Cloud Python version rechecked after push.
- [ ] Video links are real and logged out/publicly accessible.
- [ ] No internship experience is invented.

## Evidence owned by this repository

Confirmed:

- 3,000 users, 60 courses, 10,000 transactions and 60 teachers.
- 1,620 single-enrolment learners and 1,380 repeat learners.
- Repeat-learner K-means silhouette `0.109` on 24 non-redundant core features (`0.189` with redundant activity-count features retained, ARI `0.970`); Agglomerative validation `0.101`.
- K-means `k=3` is stable across 5 recorded seeds (10 pairwise comparisons: mean ARI `0.991`, min `0.977`).
- Latest-holdout cutoff-10 hit rates (766 eligible learners): personalized `21.671%`, popularity `20.366%`, uniform-random (expected) `19.529%`, rating `17.493%`.
- Paired bootstrap 95% CI `-2.219` to `+4.961` percentage points; exact two-sided McNemar `p = 0.529`.
- Temporal split differences at cutoff 10 were negative for all 4 recorded splits (`-6.364`, `-0.528`, `-1.945`, `-0.785` pp).
- Title-vs-level catalogue anomalies flagged: `CR00004` (`Advanced Python` = `Beginner`) and `CR00053` (`React for Beginners` = `Advanced`).
- `preferred_category` ties (`1,015/1,380`) and `preferred_level` ties (`554/1,380`) explicitly labelled `"Tie"`.
- `learning_depth_index` computes OLS linear slope of chronological course levels.

Not established:

- The exact original nine-feature brief.
- Real learner satisfaction or completion outcomes.
- Statistical advantage of the optional cluster/similarity ranking branches (not used by the app).
- Real-world business or educational improvement.
- Internship learning claims not supplied by the student.
