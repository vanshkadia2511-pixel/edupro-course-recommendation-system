# Project Status

| Item | Status |
|---|---|
| Audit + EDA reviewed | Complete (`seed=2026`, 500 shuffle & pair reps, legends fixed) |
| Features | Complete (OLS `learning_depth_index`, duplicate `advanced_share` removed, explicit `"Tie"` labels) |
| Segmentation | Complete (24 core features, `k=3` silhouette `0.109`; redundant-activity inflation to `0.189` logged) |
| Recommender | Complete (random, rating, popularity, and category-personalized evaluated; `category_match_rate` renamed) |
| Tests | Complete (38 passed locally via Python 3.12 `.venv`; 37 on GitHub Actions CI at `84427ad`; Ruff clean) |
| Dependency audit | 1 upstream unfixed transitive CVE (`pillow 13.0.0`, `CVE-2026-137940`, no fix version yet); temporarily ignored in `.github/workflows/ci.yml` via `--ignore-vuln CVE-2026-137940` |
| Streamlit app | Complete and verified locally (`AppTest` + HTTP `200 ok` on `http://127.0.0.1:8501`) |
| README | Complete and synced to regenerated outputs |
| Paper / report | Complete; `EduPro_Project_Report.docx` regenerated dynamically from CSVs |
| Executive summary | Complete and synced |
| CI workflow | Added (`.github/workflows/ci.yml`: Ruff, pytest, `pip-audit`) |
| GitHub repo public | Complete (`origin/master` updated to `a2e309d` with UI fixes and fresh screenshots) |
| App deployed | Verified live (`2026-12-25`, commit `a2e309d`, all 4 tabs render cleanly in light and emulated dark modes; 0 metric truncations) |
| Video A | Complete (`demonstration.mp4` — public Google Drive link verified logged-out `2026-12-25`; player buffering at 7s check) |
| Video B | Complete (`Feedback.mp4` — public Google Drive link & play button verified logged-out `2026-12-25`) |
| explain_my_project.md + cheat sheet | Complete (cheat sheet synced) |
| All 5 links public | Repo, Streamlit Cloud, Part A, and Part B verified publicly accessible (`2026-12-25`); confirm Drive playback finishes on `demonstration.mp4` |
| Submission README and data guide | Complete |
| Public project report (Markdown) | Complete and synced |
| App screenshots | Complete (4 uncropped live PNGs captured from `a2e309d` in `docs/screenshots/`: overview, history, segments, evidence) |
| Split pinned requirements (`requirements.txt` + `requirements-dev.txt`) | Complete |
| Secret and public PII scan | Completed (0 leaks) |
| Video recording guidance | Complete and synced |

## Current verified checkpoint

- PII-free learner features regenerated at `data/processed/learner_features.csv` (OLS `learning_depth_index`, no `advanced_share`, explicit `"Tie"` handling for 1,015/1,380 category ties and 554/1,380 level ties).
- Repeat-learner clusters regenerated at `data/processed/learner_clusters.csv` using 24 non-redundant core features (`segment_status` column replaces `confidence`); `k=3` silhouette is `0.109` (Agglomerative `0.101`, mean seed-stability ARI `0.991`).
- Cluster profile and metadata regenerated at `reports/cluster_profile.csv` and `reports/cluster_metadata.csv` (largest-remainder percentages sum to exactly `100.00%`).
- Recommender evaluation, uncertainty, and temporal splits regenerated with `Uniform-random (expected)` and `Rating` baselines.
- Word report `docs/EduPro_Project_Report.docx` regenerated dynamically from saved CSVs.
- Local `.venv` rebuilt on Python 3.12.10; `31` pytest tests pass; `ruff check` passes.
