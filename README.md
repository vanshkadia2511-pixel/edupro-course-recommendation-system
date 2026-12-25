<div align="center">

# 🎓 EduPro Student Course Recommendation System

**A privacy-safe course analytics, learner segmentation, and confidence-aware recommendation app built with Python, scikit-learn, and Streamlit.**

Audits 10,000 course enrolments across 3,000 learners, tests whether preference signal is real, and serves transparent course recommendations without overstating weak patterns.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1.2-150458?logo=pandas&logoColor=white)
![Data](https://img.shields.io/badge/Data-PII--Free%20CSVs-2E7D32)
![License](https://img.shields.io/badge/License-None%20(All%20Rights%20Reserved)-607D8B)

[Repository](https://github.com/vanshkadia2511-pixel/edupro-course-recommendation-system) · [Live Demo](https://vanshkadia2511-pixel-edupro-course-recommendation-appapp-9pbtht.streamlit.app/) · [Quick Start](#installation-and-quick-start) · [Model Results](#results-and-insights) · [Limitations](#limitations-and-future-improvements)

</div>

> **Transparency note:** `docs/data_source_and_privacy.md` describes the underlying platform dataset as synthetic. The live Streamlit Cloud URL was woken from inactivity sleep and verified on `2026-12-25` (serving commit `84427ad`, all 4 tabs rendering cleanly in light mode with zero exceptions).

---

## Project Preview

Uncropped live Streamlit Cloud captures from `docs/screenshots/` (light mode, `1440px` wide, no credentials required):

| Recommendations & Paths Tab (Sparse Learner) | Learning History Tab |
| :---: | :---: |
| ![Recommendations and paths tab showing U00001 low-confidence popularity fallback](docs/screenshots/app_overview.png) | ![Learning history tab showing U00001 enrolment in Data Encryption and mini-charts](docs/screenshots/app_history.png) |
| Low-confidence fallback warning, glass-box reasons, and sidebar controls | Enrolment history table plus category and level bar charts |

| Segments & Comparison Tab | Model Evidence Tab |
| :---: | :---: |
| ![Segments and comparison tab showing segment cards, bar charts, Elbow/Silhouette, and 2D PCA](docs/screenshots/app_segments.png) | ![Model evidence tab showing 4-metric holdout cards, strategy comparison, bootstrap CI, and temporal splits](docs/screenshots/app_evidence.png) |
| Side-by-side segment cards, Elbow/Silhouette validation, and 2D PCA projection | Cutoff-10 baselines, client-brief strategy comparison, uncertainty table, and temporal splits |

> **UI note (verified on live app):** Two minor visual polish issues exist in the deployed build (`84427ad`): (1) hardcoded light card/caption CSS lacked explicit dark text colors in dark-mode browsers, and (2) narrow 2-column sidebar metric cards truncated labels/values (`Enrolme...`, `Avg/cate...`, and `3...` for `394.26`; `Female` also truncated at `768–1024px`). Both are fixed locally (`.streamlit/config.toml` sets `[theme] base = "light"`, explicit `#1c2822` text colors were added to cards/metrics with the hardcoded caption override removed, and sidebar columns plus profile/expander metrics use responsive sizing and label wrapping); push to `origin/master` and re-capture `docs/screenshots/` to update the live app. Screenshots above were captured from `84427ad` in light mode.

**Key dataset pattern at a glance:**

| Enrolments per Learner (Empty 5–8 Gap) | Course Rating vs. Popularity (Spearman ρ = 0.281) |
| :---: | :---: |
| ![Histogram of enrolments per learner showing a gap between 5 and 8 enrolments](reports/figures/01_enrolments_per_user.png) | ![Scatter plot of course rating vs enrolments colored by paid vs free](reports/figures/05_rating_vs_popularity.png) |
| `1,620` learners have 1 enrolment; `454` power learners (9–16) generate `62.2%` of recorded revenue. | Weak positive rating–enrolment correlation (`rho = 0.281`, `p = 0.029`, uncorrected); `140–196` enrolments per course. |

---

## Quick Navigation

- [Project Overview](#project-overview)
- [Client Brief Alignment](#client-brief-alignment)
- [What Makes This Project Unique](#what-makes-this-project-unique)
- [Problem → Solution → Value](#problem--solution--value)
- [Key Features](#key-features)
- [How the Project Works](#how-the-project-works)
- [Architecture and Technology Stack](#architecture-and-technology-stack)
- [Project Folder Structure](#project-folder-structure)
- [Installation and Quick Start](#installation-and-quick-start)
- [How to Use the Application](#how-to-use-the-application)
- [Sample Inputs and Outputs](#sample-inputs-and-outputs)
- [Results and Insights](#results-and-insights)
- [Testing and Quality](#testing-and-quality)
- [Deployment and Demo](#deployment-and-demo)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Security and Privacy](#security-and-privacy)
- [Documentation and References](#documentation-and-references)
- [License and Author](#license-and-author)

---

## Project Overview

EduPro is an end-to-end course analytics and recommendation prototype built from `3,000` learner records, `60` courses, `10,000` enrolment transactions (spanning `2025-01-01` to `2025-12-30`), and `60` anonymized teacher records.

**Why it exists:** Many course-recommendation demos claim high personalization accuracy even when learner histories are sparse or nearly random. EduPro takes the opposite approach:

1. **Audits data quality first** — checking missing values, duplicates, orphan IDs, pricing mismatches, and catalogue anomalies.
2. **Protects learner privacy** — stripping personal identifiers (`UserName`, `Email`, `TeacherName`, `PaymentMethod`) from public data, processed outputs, and the web app.
3. **Evaluates honestly** — comparing category-based ranking against popularity, rating, and uniform-random baselines using chronological holdouts, bootstrap uncertainty, exact McNemar testing, and repeated temporal splits.
4. **Communicates uncertainty in the UI** — labeling sparse-history recommendations as **Low confidence** and clearly stating that repeat-learner clusters are descriptive, not reliable learner identities.

**Who it is for:** Data/ML reviewers, product managers, government/public-sector stakeholders, educators, and clients who want to see how to build and honestly evaluate a privacy-safe recommender under weak preference signal.

---

## Client Brief Alignment

Every requirement from the supplied EduPro client brief (referencing **Unified Mentor** and **Toronto Government Parks, Forestry & Recreation** framing; *no City of Toronto endorsement or live data is claimed*) maps directly to verified files in this repository:

| Client Brief Requirement | Implementation | Status |
| :--- | :--- | :--- |
| Dataset fields (`UserID`, `Age`, `Gender`, `CourseID`, `Category`, `Type`, `Level`, `Rating`, `Date`, `Amount`) | `data/raw/*.csv`, `src/features.py` (PII excluded) | `IMPLEMENTED` |
| All 9 engineered features (incl. `beginner vs advanced ratio`) | `src/features.py` (`enrolment_count`, `average_courses_per_category`, `enrollment_frequency`, `preferred_category`, `preferred_level`, `average_course_rating`, `average_spend`, `category_diversity`, **`learning_depth_ratio`** + OLS `learning_depth_index`) | `IMPLEMENTED` |
| Normalize numeric, encode categorical, reduce sparse noise | `src/modeling.py` (`StandardScaler`, `enrolment_count >= 2` filter, `evaluate_categorical_encoding_impact()`) | `IMPLEMENTED` |
| K-Means + Hierarchical + Elbow & Silhouette | `src/modeling.py` + `reports/figures/08_elbow_and_silhouette.png` | `IMPLEMENTED` |
| Cluster-aware, content-based, similar-learner, rating-weighted recommender | `src/recommender.py` (`rating_weight`, `use_content_similarity`, `cluster_assignments`, `learner_profiles`) | `IMPLEMENTED` |
| Silhouette, Intra-Cluster Similarity, Precision, Engagement Lift (Proxy) | `reports/cluster_evaluation.csv`, `intra_cluster_similarity.csv`, `recommender_strategy_comparison.csv` | `IMPLEMENTED` |
| Learner profile explorer (all 9 features) & assigned segment | `app/app.py` sidebar expander + segment badge | `IMPLEMENTED` |
| Cluster visualization dashboard & segment comparison panels | `app/app.py` `Segments & comparison` tab (cards, bar charts, Elbow/Silhouette, 2D PCA) | `IMPLEMENTED` |
| Recommended learning paths + level/category filters | `build_learning_path()` + `Ranked list` / `Learning path` toggle + filters in `app/app.py` | `IMPLEMENTED` |
| Research paper, live Streamlit dashboard, Gov't executive summary | `docs/project_report.md`, `docs/EduPro_Project_Report.docx`, `app/app.py`, `docs/executive_summary.md` | `IMPLEMENTED` *(live URL verified)* |

---

## What Makes This Project Unique

1. **Glass-Box Recommendations ("Why Recommended"):** Every course card explains its exact score ingredients (`category match`, `content similarity`, `cluster/global popularity`, `similar learners`, and `rating`).
2. **Dual-Mode Audited Recommender:** Defaults to the strictly evaluated `Category + Popularity` mode while offering an opt-in **`Hybrid Cluster-Aware (Client Brief)`** mode with an explicit descriptive/leakage caveat banner.
3. **Leak-Free vs. Descriptive Strategy Benchmarking:** Evaluates all baselines and client-brief hybrids side-by-side (`recommender_strategy_comparison.csv`) and explicitly marks full-dataset cluster/profile lookups as **not strictly leak-free**.
4. **Encoding & Redundancy Sensitivity Audits:** Proves quantitatively why excluding redundant activity counts (`0.189 → 0.109` silhouette) and `Gender` (`0.109 → 0.094` silhouette at `k=3`) prevents inflated or biased clusters.
5. **Anomaly-Flagged Learning Paths:** Groups recommendations into `Beginner → Intermediate → Advanced` stages and flags title-vs-level catalogue mismatches (`CR00004`, `CR00053`) right on the course card.
6. **Public-Sector Governance Readiness:** Dedicated government-stakeholder executive summary (`docs/executive_summary.md`) addressing demographic parity, zero-PII enforcement, and youth safety (`433` learners aged `15–17`).

---

## Problem → Solution → Value

| Problem | Implemented Project Solution | Supported Benefit / Evidence |
| :--- | :--- | :--- |
| `54.0%` of learners (`1,620 / 3,000`) have only **1 enrolment**, making personalized signals unreliable | `src/recommender.py` routes learners with `< 2` distinct seen courses to a popularity fallback tagged **`Low` confidence** | Avoids presenting generic guesses as personalized recommendations |
| Raw platform exports contain PII (`UserName`, `Email`, `TeacherName`, `PaymentMethod`) | `data/raw/` holds only PII-free schemas; `src/features.py` raises a `ValueError` if forbidden columns enter features; `.gitignore` excludes `/datasets/` | Safe to share code, processed CSVs, and the Streamlit app publicly |
| Redundant activity-count features can inflate clustering scores | `src/modeling.py` drops `distinct_courses`, `category_diversity`, `average_courses_per_category`, and duplicate `advanced_share` by default | Prevents mistaking activity-count inflation (`0.189` silhouette) for stronger separation (`0.109` core) |
| Offline point estimates hide statistical uncertainty | `src/recommender.py` computes `Uniform-random`, `Rating`, `Popularity`, and `Category-personalized` baselines, 10,000-rep bootstrap CIs, McNemar test, and 4 calendar splits | Shows reviewers honestly that the `+1.305 pp` cutoff-10 gain is **not statistically significant** (`p = 0.529`) |
| Catalogue inconsistencies distort naive metadata rules | `scripts/02_final_audit.py` flags duplicate titles, low-priced paid courses, and title-vs-level mismatches | Surfaces concrete data-cleanup items before trusting course metadata |

---

## Key Features

### Implemented Features

| Feature | What It Does | Why It Matters | Status |
| :--- | :--- | :--- | :--- |
| **Data Audit & Anomaly Detection** | Checks row counts, nulls, duplicates, orphan IDs, date parsing, price consistency, teacher–category match, and title-vs-level mismatches | Establishes verified baseline quality before modeling | `IMPLEMENTED` |
| **Exploratory Data Analysis (EDA)** | Generates 7 figures and runs 500-repetition shuffle and course-pair tests (`SEED = 2026`) | Measures whether learner choices actually beat random shuffling | `IMPLEMENTED` |
| **PII-Free Feature Engineering** | Builds `(3000, 34)` learner table with client-brief `learning_depth_ratio` (`Adv/(Beg+Adv)`), OLS `learning_depth_index`, 30-day `enrollment_frequency`, category/level shares, and explicit `"Tie"` labels | Matches all 9 brief features while capturing progression across intermediate courses | `IMPLEMENTED` |
| **Repeat-Learner Clustering** | Fits K-means (`k=3`, 24 core features) on `1,380` repeat learners; compares `k=2..6`, GMM, Agglomerative, DBSCAN, 5-seed ARI, redundancy impact, categorical encoding impact, and Elbow/Silhouette figure | Separates descriptive segments from `1,620` sparse learners (`cluster = -1`) | `IMPLEMENTED` |
| **Dual-Mode Confidence-Aware Recommender** | Default evaluated mode (`Category + Popularity`) plus client-brief `Hybrid Cluster-Aware` mode (`content similarity`, `cluster popularity`, `similar learners`, `rating weighting`) with glass-box score reasons and `Learning path` view | Transparently balances audited baselines with full client-brief capabilities | `IMPLEMENTED` |
| **Chronological & Strategy Evaluation** | Holds out latest enrolment per eligible learner (`766` users) plus 4 calendar splits; compares random, rating, popularity, category, content/rating hybrids, and descriptive full hybrid (`engagement_lift_proxy` included) | Prevents hidden future-data leakage and quantifies uncertainty honestly | `IMPLEMENTED` |
| **Interactive Streamlit Web App** | 4-tab UI (`Recommendations & paths`, `Learning history`, `Segments & comparison`, `Model evidence`) with HTML-escaped cards, 9-feature explorer, Elbow/Silhouette plot, segment panels, and 2D PCA | Lets non-technical stakeholders inspect learners, paths, segments, and evidence without code | `IMPLEMENTED` |
| **Dynamic Word Report Generator** | Builds `docs/EduPro_Project_Report.docx` directly from saved CSV outputs via `scripts/03_generate_report.py` | Keeps written report numbers synced with pipeline outputs | `IMPLEMENTED` |

### Evaluation Guardrail Note

- By default, `app/app.py` uses the strictly leak-free `Evaluated (Category + Popularity)` mode.
- Selecting **`Hybrid Cluster-Aware (Client Brief)`** activates `cluster_assignments`, `learner_profiles`, `use_content_similarity=True`, and `rating_weight=0.5`, displaying an explicit warning that full-dataset cluster/profile lookups are descriptive only.

### Not Implemented / Planned

- Live database backend, user authentication, or clickstream/outcome tracking (`NOT IMPLEMENTED`).
- A/B testing or live learner satisfaction/completion measurement (`NOT IMPLEMENTED`).
- Automated scheduled data ingestion or retraining pipeline (`NOT IMPLEMENTED`).

---

## How the Project Works

```mermaid
flowchart LR
    A["PII-Free Raw CSVs (data/raw/)"] --> B["Audit & EDA (scripts/02_final_audit.py, 02_eda.py)"]
    B --> C["Feature Engineering (src/features.py)"]
    C --> D["Repeat-Learner Clustering (src/modeling.py)"]
    A --> E["Chronological Evaluation (src/recommender.py)"]
    C --> F["Streamlit App (app/app.py)"]
    D --> F
    E --> F
    F --> G["Unseen Course Recommendations (3-10) + Model Evidence"]
```

In plain language:

1. **Input:** Four PII-free CSV tables (`Users`, `Courses`, `Transactions`, `Teachers`) stored locally in `data/raw/`.
2. **Audit & EDA:** Scripts verify zero missing values/duplicates/orphans, flag catalogue anomalies, and run shuffle tests to check how strong learner preferences really are.
3. **Processing & Features:** Each learner is summarized into 34 columns (activity counts, spend, category/level shares, `"Tie"` flags, `learning_depth_ratio`, and chronological OLS `learning_depth_index`), excluding all PII.
4. **Modeling & Evaluation:** Repeat learners (`>= 2` enrolments) are grouped descriptively via K-means (`k=3`, 24 core features). Separately, `src/recommender.py` evaluates next-course ranking on `766` eligible learners using strictly earlier transactions.
5. **Output & Benefit:** The Streamlit app lets anyone pick a learner ID, filter by category/level, inspect `3–10` unseen courses with clear confidence labels, view history, explore the descriptive PCA/segment dashboard, and review the full offline evidence.

---

## Architecture and Technology Stack

```mermaid
flowchart TB
    subgraph Offline["Offline Reproducible Pipeline (scripts/00_reproduce.py)"]
        Raw["data/raw/*.csv"] --> Audit["scripts/02_final_audit.py"]
        Raw --> EDA["scripts/02_eda.py"]
        Raw --> Feat["src/features.py"]
        Feat --> Mod["src/modeling.py"]
        Raw --> Rec["src/recommender.py"]
        Audit --> Proc["data/processed/*.csv"]
        Feat --> Proc
        Mod --> Proc
        Audit --> Rep["reports/*.txt, *.csv, figures/*.png"]
        EDA --> Rep
        Mod --> Rep
        Rec --> Rep
        Rep --> Docx["scripts/03_generate_report.py -> docs/EduPro_Project_Report.docx"]
    end

    subgraph Runtime["Interactive Web App (Streamlit)"]
        Raw --> App["app/app.py"]
        Proc --> App
        Rep --> App
        RecLib["recommend_for_user()"] --> App
        ModLib["prepare_repeat_learner_matrix()"] --> App
        App --> UI["4 Tabs: Recommendations & paths | Learning history | Segments & comparison | Model evidence"]
    end
```

### Technology Stack

| Layer | Technology (Pinned Version) | Purpose in This Project |
| :--- | :--- | :--- |
| Language | **Python `3.12`** (verified `3.12.10` locally) | Runs the data pipeline, modeling, tests, and web app |
| Data Processing | **pandas `3.1.2`**, **NumPy `2.5.5`** | Loads CSVs, parses mixed/ISO dates, joins tables, builds features, and vectorizes bootstrap sampling |
| Machine Learning | **scikit-learn `1.10.0`** | Standardizes features (`StandardScaler`), runs K-means, Agglomerative, GMM, DBSCAN, cosine similarity, and 2D PCA |
| Statistics | **SciPy `1.18.1`** | Computes Spearman/chi-square/Mann-Whitney EDA tests and the exact two-sided binomial McNemar test |
| Visualization | **Matplotlib `3.11.2`** | Generates saved EDA figures (`01–07`), the PCA scatter plot, and the temporal-split comparison chart |
| Web Interface | **Streamlit `1.68.0`** | Serves the interactive 4-tab app with cached CSV loading and sliders/filters |
| Testing & QA | **pytest `9.2.0`**, **ruff `0.17.8`**, **pip-audit `2.10.1`** | Automated unit/contract tests, linting, and runtime dependency CVE scanning (`requirements-dev.txt`) |
| Reporting | **python-docx `1.2.0`** | Regenerates `docs/EduPro_Project_Report.docx` dynamically from saved CSV reports |
| CI | **GitHub Actions** (`.github/workflows/ci.yml`) | Runs Ruff, pytest, and `pip-audit` on pushes/PRs to `master`/`main` (Python `3.12`) |

> **Storage:** Flat CSV files only — **no database**, **no external APIs**, and **no environment variables** are used.

---

## Project Folder Structure

Real workspace layout (excluding `.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.vscode/`, and git-ignored `/datasets/`):

```text
edupro-course-recommendation-system/
│
├── .github/workflows/
│   └── ci.yml                          # GitHub Actions: Ruff, pytest, pip-audit
├── .streamlit/
│   └── config.toml                     # Headless mode, XSRF protection, telemetry off
├── app/
│   └── app.py                          # Streamlit 4-tab web application
├── data/
│   ├── README.md                       # Schema and privacy rules for data files
│   ├── raw/                            # PII-free source CSVs (Users, Courses, Transactions, Teachers)
│   └── processed/                      # Generated PII-free Users, learner_features, learner_clusters
├── docs/
│   ├── screenshots/                    # 4 uncropped live PNGs (overview, history, segments, evidence)
│   ├── STATUS.md                       # Project status checklist and checkpoint summary
│   ├── data_source_and_privacy.md      # Provenance, privacy boundaries, ownership note
│   ├── decisions.md                    # Fixed seed (2026), tier scope, narrative decisions
│   ├── executive_summary.md            # Concise summary of audit, clusters, and recommender
│   ├── project_report.md               # Markdown project report
│   ├── EduPro_Project_Report.docx      # Generated Word report built from saved CSVs
│   ├── references.md                   # Verified official documentation links
│   ├── release_preparation.md          # Release checklist and evidence ledger
│   ├── state_review.md                 # Audit/remediation log from baseline to current state
│   └── ...                             # Study/viva notes (cheat_sheet, viva_25_questions, etc.)
├── notebooks/                          # Empty directory (no notebooks included)
├── reports/
│   ├── figures/                        # 7 saved EDA PNG charts (01_... to 07_...)
│   ├── data_audit_report.txt           # Latest audit output (+ *_baseline.txt)
│   ├── eda_summary.txt                 # Latest EDA & shuffle test summary (+ *_baseline.txt)
│   ├── recommender_evaluation.txt      # Plain-text chronological & temporal evaluation report
│   └── *.csv                           # Saved clustering, stability, redundancy, and recommender CSVs
├── scripts/
│   ├── 00_reproduce.py                 # End-to-end runner for audit, EDA, features, modeling, eval, report
│   ├── 01_data_audit.py                # Legacy/baseline audit script
│   ├── 02_eda.py                       # EDA, shuffle/co-occurrence tests, and figures 01-07
│   ├── 02_final_audit.py               # Public PII-free audit and anomaly detection
│   └── 03_generate_report.py           # Dynamic Word report generator
├── src/
│   ├── features.py                     # Date parsing, OLS depth slope, tie-aware learner features
│   ├── modeling.py                     # Core 24-feature matrix, K-means/GMM/Agglomerative/DBSCAN, ARI
│   └── recommender.py                  # Ranking, fallbacks, holdout eval, bootstrap CI, temporal splits
├── tests/                              # 10 pytest modules (37 tests total)
├── .env.example                        # Documents that no env vars are required
├── .gitignore                          # Excludes .venv/, /datasets/, .env, keys, caches
├── README.md                           # Project documentation (this file)
├── requirements.txt                    # Pinned runtime dependencies
└── requirements-dev.txt                # Pinned test, lint, audit, and docx dependencies
```

---

## Installation and Quick Start

### Prerequisites

- **Python `3.12`** (verified locally with Python `3.12.10` on Windows)
- **Git** (to clone the repository)

### 1. Clone the repository

```powershell
git clone https://github.com/vanshkadia2511-pixel/edupro-course-recommendation-system.git
cd edupro-course-recommendation-system
```

### 2. Create a virtual environment and install dependencies

**Windows (PowerShell — matches verified `.venv` setup):**

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt -r requirements-dev.txt
```

**macOS / Linux (`UNVERIFIED` in this session):**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
```

> **Runtime only:** If you only want to run the Streamlit app without tests or report generation, install only `-r requirements.txt`.

### 3. Environment variables & database

- **Environment variables:** None required (confirmed in `.env.example`).
- **Database:** None — the app reads directly from `data/raw/`, `data/processed/`, and `reports/`.

### 4. Launch the Streamlit app

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app/app.py --server.headless true --server.address 127.0.0.1 --server.port 8501
```

Open **`http://127.0.0.1:8501`** in your browser.

### 5. Reproduce all audits, features, models, and reports

```powershell
& '.\.venv\Scripts\python.exe' scripts/00_reproduce.py
```

Or run individual stages:

```powershell
& '.\.venv\Scripts\python.exe' scripts/02_final_audit.py
& '.\.venv\Scripts\python.exe' scripts/02_eda.py data/raw
& '.\.venv\Scripts\python.exe' src/features.py
& '.\.venv\Scripts\python.exe' src/modeling.py
& '.\.venv\Scripts\python.exe' src/recommender.py
& '.\.venv\Scripts\python.exe' scripts/03_generate_report.py
```

---

## How to Use the Application

1. **Select a learner** in the **`Learner profile explorer`** sidebar (`Learner ID`). Expand **`9 engineered learner features`** to view every client-brief metric (`Enrolments`, `Avg/category`, `Freq / 30d`, `Diversity`, `Avg spend`, `Avg rating`, `Preferred category`, `Preferred level`, `Depth ratio`, plus OLS `Depth slope`).
2. **Choose recommendation controls:**
   - **Recommendation mode:** `Evaluated (Category + Popularity)` (default, leak-free) or `Hybrid Cluster-Aware (Client Brief)`.
   - **Display view:** `Ranked list` or `Learning path` (`Beginner → Intermediate → Advanced` stages).
   - **Recommendations slider:** `3` to `10` unseen courses (default `5`).
   - **Category / Level filters:** `All` or specific category/level.
3. **Explore the four tabs:**
   - **`Recommendations & paths`** — Course cards with **`Low confidence`** / **`Provisional`** badges, **"Why recommended"** score breakdowns, and catalogue-anomaly warnings (`CR00004`, `CR00053`).
   - **`Learning history`** — Enrolment table plus category and level mini-charts.
   - **`Segments & comparison`** — Side-by-side segment panels (spend, enrolments, paid share, level mix, top categories, **intra-cluster cosine similarity**), Elbow & Silhouette figure, 2D PCA plot, and encoding/redundancy audit tables.
   - **`Model evidence`** — Cutoff-10 baseline cards, **client-brief strategy comparison bar chart & table** (incl. `engagement_lift_proxy`), paired bootstrap/McNemar uncertainty table, and repeated temporal-split chart.

---

## Sample Inputs and Outputs

All records below are **actual project data** extracted from repository CSVs (not illustrative mock data).

### Sample Input Records (`data/raw/`)

**`Users.csv`** (columns: `UserID, Age, Gender`)

| UserID | Age | Gender |
| :--- | :---: | :--- |
| `U00001` | `15` | `Male` |
| `U00002` | `29` | `Female` |
| `U00003` | `33` | `Female` |

**`Courses.csv`** (first 3 rows)

| CourseID | CourseName | CourseCategory | CourseType | CourseLevel | CoursePrice | CourseDuration | CourseRating |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CR00001` | Python Basics | Programming | Paid | Beginner | `472.28` | `11` | `4.74` |
| `CR00002` | Java Programming | Programming | Free | Intermediate | `0` | `37.7` | `2.43` |
| `CR00003` | C++ for Beginners | Programming | Free | Beginner | `0` | `19.53` | `3.85` |

**`Transactions.csv`** (examples for sparse learner `U00001` and repeat learner `U00003`)

| TransactionID | UserID | CourseID | TransactionDate | Amount | TeacherID |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `TT02675` | `U00001` | `CR00034` | `2/11/2025` | `394.26` | `TC00031` |
| `TT00001` | `U00003` | `CR00016` | `25/10/2025` | `0` | `TC00040` |
| `TT00002` | `U00003` | `CR00037` | `13/1/2025` | `0` | `TC00040` |

### Sample Processed & Evaluation Outputs

**`data/processed/learner_clusters.csv`**

| UserID | cluster | segment_status |
| :--- | :---: | :--- |
| `U00001` | `-1` | `insufficient_history` |
| `U00002` | `-1` | `insufficient_history` |
| `U00003` | `2` | `repeat_assigned` |
| `U00004` | `2` | `repeat_assigned` |

**`reports/recommender_holdout_predictions.csv`** (first eligible row)

- `UserID`: `U01720` | `target_date`: `2025-12-28` | `target_course`: `CR00006` (`Design`)
- `training_enrolments`: `14` | `unseen_courses`: `46` | `unseen_same_category_share`: `0.0652`
- `popularity_top_10`: `['CR00021', 'CR00058', 'CR00025', 'CR00048', 'CR00043', 'CR00042', 'CR00054', 'CR00007', 'CR00055', 'CR00036']`
- `personalized_top_10`: `['CR00021', 'CR00025', 'CR00043', 'CR00042', 'CR00007', 'CR00036', 'CR00039', 'CR00041', 'CR00005', 'CR00008']`

---

## Results and Insights

All metrics below are copied directly from saved report outputs in `reports/` (`SEED = 2026`).

### 1. Data Audit (`reports/data_audit_report.txt`)

- **Row counts:** `3,000` users (`433` aged `15–17`), `60` courses (`12` categories, `3` levels), `10,000` transactions (`2025-01-01` to `2025-12-30`), `60` teachers.
- **Integrity:** `0` missing values, `0` duplicates, `0` orphan IDs, `0` unparseable dates, `0` amount mismatches, `0` repeat user–course pairs.
- **Learner density:** `1,620` with 1 enrolment; `926` with 2–4; **`0` with 5–8**; `454` with 9–16 (`1,380` repeat learners total).
- **Teacher–course category match:** `41.1%` (`0.411`) of transactions.
- **Known catalogue anomalies:**
  - Duplicate title `Deep Learning`: `CR00028` (`Machine Learning`, Paid, `0.78`) vs. `CR00049` (`Artificial Intelligence`, Paid, `415.51`).
  - Duplicate title `Natural Language Processing`: `CR00029` (`Machine Learning`) vs. `CR00047` (`Artificial Intelligence`).
  - Title-vs-level mismatches: `CR00004` (`Advanced Python` labeled `Beginner`) and `CR00053` (`React for Beginners` labeled `Advanced`).
  - Suspicious paid price `< 5`: `CR00028` (`0.78`).

### 2. Preference Signal & Revenue (`reports/eda_summary.txt`)

- **Revenue concentration (EDA-only tier):** Total revenue `911,323.47`; the `454` power learners (`9–16` enrolments, `15.1%` of users) account for **`62.2%` of revenue**. Demographics (age `p = 0.923`, gender `V = 0.000`, `p = 1.000`) do **not** explain the light/power split.
- **Shuffle test (`500` reps, `1,380` repeat learners):**
  - Category diversity: observed `0.849` vs. random `0.854 ± 0.003` (`z = -1.47`, `emp_p = 0.1497`).
  - Top-category share: observed `0.394` vs. random `0.390 ± 0.003` (`z = +1.14`, `emp_p = 0.2495`).
  - Top-level share: observed `0.594` vs. random `0.582 ± 0.005` (`z = +2.35`, `emp_p = 0.0220`, uncorrected).
  - Course-pair co-occurrence spread (`500` reps): observed `4.66` vs. random `5.11 ± 0.20` (`z = -2.19`, `emp_p = 0.0220`, uncorrected; not strong positive pair structure).
  - Enrolment order vs. course level: Spearman `rho = -0.002`, `p = 0.876`.
- **Feature tie prevalence (verified on `data/processed/learner_features.csv`):** `1,015 / 1,380` repeat learners tie for `preferred_category`; `554 / 1,380` tie for `preferred_level` (explicitly labelled `"Tie"`).

| Category Share by Tier | Monthly Enrolments (2025) |
| :---: | :---: |
| ![Horizontal bar chart comparing category share between Light and Power tiers](reports/figures/02_category_by_tier.png) | ![Line chart of monthly enrolments across 2025](reports/figures/07_monthly.png) |
| Chi-square category × tier: `V = 0.038`, `p = 0.1960` (weak). | Stable monthly volume: `762–899` enrolments (`CV = 0.048`). |

### 3. Repeat-Learner Clustering (`reports/cluster_*.csv`, `segment_comparison.csv`, `clustering_encoding_impact.csv`)

Core matrix: **`(1380, 24)`** standardized numeric features (`distinct_courses`, `category_diversity`, `average_courses_per_category`, `advanced_share`, and `learning_depth_ratio` excluded from clustering to avoid redundancy).

![Elbow method and Silhouette score validation across k=2 to 6](reports/figures/08_elbow_and_silhouette.png)

| Segment | Learners | Share (%) | Median / Mean Enrol. | Median / Mean Spend | Paid % | Depth Ratio | Intra-Cluster Cos. Sim. | Top Categories |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `366` | `26.52%` | `2.0` / `2.48` | `415.51` / `434.97` | `60.5%` | `0.382` | `0.3580` | AI (`19.7%`), Project Mgmt (`12.6%`), Business (`11.5%`) |
| `1` | `562` | `40.72%` | `2.0` / `2.51` | `0.00` / `69.64` | `17.4%` | `0.537` | `0.3183` | Design (`11.9%`), Web Dev (`11.7%`), Marketing (`10.8%`) |
| `2` | `452` | `32.75%` | `13.0` / `13.42` | `1213.69` / `1253.57` | `36.9%` | `0.484` | `0.6878` | Data Science (`9.3%`), Finance (`8.9%`), Project Mgmt (`8.7%`) |

*(Independent rounding sums to `99.99%`; `reports/cluster_metadata.csv` uses largest-remainder rounding to `100.00%`.)*

- **Separation is weak (`k=3`):** K-means silhouette **`0.109`** (Calinski-Harabasz `133.73`, Davies-Bouldin `2.91`). Agglomerative `k=3` silhouette `0.101`; GMM `k=3` silhouette `0.104`.
- **DBSCAN found no useful dense clusters:** `0` clusters (`1,380` noise points) for `eps = 0.5–1.25`; `1` cluster (`1,374` and `983` noise points) for `eps = 1.5, 2.0`.
- **Redundancy audit:** Retaining the 3 redundant activity-count features (`(1380, 27)`) inflates `k=3` silhouette from `0.109` to `0.189` (`ARI = 0.970` vs. core).
- **Categorical encoding audit (`clustering_encoding_impact.csv`):** Adding one-hot `Gender` **reduces** silhouette at `k=3` (`0.109 → 0.094`, `ARI = 0.985`) and collapses `k=6` (`0.153 → 0.037`), supporting non-demographic clustering.
- **Seed stability (`5` seeds, `10` pairs):** `k=3` mean ARI **`0.991`** (min `0.977`). High seed stability means the partition is reproducible, **not** that clusters are strongly separated.

### 4. Chronological Recommender Evaluation (`reports/recommender_evaluation.txt`)

Protocol: hold out each eligible learner's latest enrolment (`766` learners with `>= 3` enrolments and `>= 2` strictly earlier), using only strictly earlier events for history and popularity and excluding seen courses.

| Model | Cutoff | Hit Rate | Precision@k | MRR | `category_match_rate` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Uniform-random (expected)` | `5` | `9.765%` | `0.019529` | `0.044591` | `0.085426` |
| `Rating` | `5` | `9.008%` | `0.018016` | `0.039861` | `0.080157` |
| `Popularity` | `5` | `11.358%` | `0.022715` | `0.048803` | `0.097389` |
| `Category-personalized` | `5` | `10.574%` | `0.021149` | `0.051697` | `0.077023` |
| `Uniform-random (expected)` | `10` | `19.529%` | `0.019529` | `0.057200` | `0.085426` |
| `Rating` | `10` | `17.493%` | `0.017493` | `0.050777` | `0.081462` |
| `Popularity` | `10` | `20.366%` | `0.020366` | `0.059734` | `0.089164` |
| `Category-personalized` | `10` | **`21.671%`** | **`0.021671`** | **`0.066263`** | `0.073890` |

- **Paired cutoff-10 difference (`Category-personalized` minus `Popularity`):** **`+1.305 percentage points`**, bootstrap 95% CI **`-2.219` to `+4.961` pp**, exact two-sided McNemar **`p = 0.529`** (`107` vs. `97` discordant hits). **Not statistically significant.**
- **Repeated calendar temporal splits (cutoff 10, `Category-personalized` − `Popularity`):**

| Split Date | Users | Random Expected | Popularity | Personalized | Difference (pp) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2025-03-01` | `330` | `17.503%` | `23.333%` | `16.970%` | **`-6.364 pp`** |
| `2025-06-01` | `568` | `18.172%` | `14.965%` | `14.437%` | **`-0.528 pp`** |
| `2025-09-01` | `617` | `18.997%` | `20.746%` | `18.801%` | **`-1.945 pp`** |
| `2025-12-01` | `382` | `20.182%` | `22.513%` | `21.728%` | **`-0.785 pp`** |

All **4 / 4** repeated temporal splits were negative for category personalization vs. popularity. `category_match_rate` measures raw mean category overlap (not lift over baseline); taking courses in a category reduces remaining unseen courses in that category.

#### Client-Brief Strategy Comparison (`reports/recommender_strategy_comparison.csv`, cutoff 10, `n = 766`)

| Strategy | Hit@10 | Precision@10 | MRR@10 | `engagement_lift_proxy` | Evaluation Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Uniform-random (expected)` | `19.529%` | `0.019529` | `0.057200` | `0.0000` | Analytical random baseline |
| `Rating` | `17.493%` | `0.017493` | `0.050777` | `-0.0040` | Leak-free baseline |
| `Popularity` | `20.366%` | `0.020366` | `0.059734` | `+0.0037` | Leak-free baseline |
| `Category-personalized` | `21.671%` | `0.021671` | `0.066263` | `-0.0115` | Leak-free baseline |
| `Category + Rating (0.5)` | `21.802%` | `0.021802` | `0.063449` | `-0.0123` | Leak-free client hybrid |
| **`Content + Pop + Rating (0.5)`** | **`22.454%`** | **`0.022454`** | `0.062571` | `-0.0098` | Leak-free client hybrid (`cat+level+type` cosine) |
| `Full Hybrid (Cluster + Content + Similar + Rating)` | `25.196%` | `0.025196` | `0.072479` | `-0.0020` | **Descriptive only:** uses full-dataset clusters/profiles (not strictly leak-free) |

> `engagement_lift_proxy` = `category_match_rate` minus mean unseen same-category share (offline category-overlap proxy only — **not** measured live engagement lift).

---

## Testing and Quality

Run locally via Python `3.12.10` `.venv`:

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -v
& '.\.venv\Scripts\ruff.exe' check app src scripts tests
& '.\.venv\Scripts\pip-audit.exe' -r requirements.txt
```

**Verification status in this session:**

| Check | Command | Status |
| :--- | :--- | :--- |
| Automated test suite (10 files) | `pytest -q` | **`TESTED` — `38 passed, 1 warning`** (warning: `PytestCacheWarning`, `[WinError 5]` creating `.pytest_cache/v/cache`) |
| Linting | `ruff check app src scripts tests` | **`TESTED` — `All checks passed!`** |
| Streamlit `AppTest` smoke check | `AppTest.from_file("app/app.py")` | **`TESTED` — `0` exceptions** in default mode and in `Hybrid Cluster-Aware` + `Learning path` view |
| Dependency audit | `python -m pip_audit -r requirements.txt` | **`TESTED` — `1` unfixed upstream transitive CVE (`pillow 13.0.0`, `CVE-2026-137940`, no fix version yet)**; temporarily ignored in CI via `--ignore-vuln CVE-2026-137940` so new CVEs still fail the build |
| GitHub Actions CI | `.github/workflows/ci.yml` | **`VERIFIED` — Ruff & all 37 tests pass on Python `3.12.16` (`ubuntu-latest`)**; temporarily ignores `CVE-2026-137940` (disclosed above) |
| App contract checks | `tests/test_app_contract.py` | Included in pytest run: verifies HTML escaping (incl. reason/warning text), `page_config` order, default evaluated-only mode, opt-in hybrid caveats, and `width="stretch"` |

---

## Deployment and Demo

- **GitHub Repository:** `https://github.com/vanshkadia2511-pixel/edupro-course-recommendation-system` (read from `.git/config`)
- **Public Streamlit URL:** `https://vanshkadia2511-pixel-edupro-course-recommendation-appapp-9pbtht.streamlit.app/` (`VERIFIED` on `2026-12-25` at commit `84427ad` — woken from inactivity sleep; all 4 tabs load with zero exceptions in light mode; minor dark-mode contrast and sidebar metric truncation issues noted under [Project Preview](#project-preview))
- **Demo Credentials:** None required. Select any `Learner ID` (try `U00001` for sparse fallback and `U00003` for a repeat learner).
- **Submission Video Links:** `[NEEDS INPUT]` — pending owner recording (`docs/STATUS.md` lists Video A and Video B as not started).

---

## Limitations and Future Improvements

### Current Limitations

- **Weak preference signal:** Shuffle tests and 4/4 negative temporal splits show category personalization does not reliably beat popularity on this dataset.
- **Weak cluster separation:** K-means `k=3` silhouette is `0.109`; clusters must not be treated as true learner personas.
- **No live validation:** Offline hit-rate checks do not measure real course completion, satisfaction, or revenue lift.
- **No backend services:** No database, authentication, or event logging.
- **Catalogue anomalies & minors:** Duplicate titles (`Deep Learning`, `Natural Language Processing`), title-vs-level mismatches (`CR00004`, `CR00053`), suspicious paid price (`CR00028` = `0.78`), and `433` users aged `15–17` remain in raw data.
- **Synthetic dataset:** Results reflect this dataset and cannot be generalized directly to live learners.

### Planned / Recommended Future Improvements

- Push the local dark-mode contrast and sidebar metric layout fixes (`.streamlit/config.toml`, `app/app.py`) to `origin/master`, verify the redeployed Streamlit Cloud build, and re-capture `docs/screenshots/`.
- Clean or standardize flagged catalogue metadata with platform owners.
- Evaluate the unused cluster-popularity and 20-learner similarity branches in `src/recommender.py` on chronological holdouts before enabling them in the app.
- Add richer interaction logs (time on course, completion, quiz scores, explicit interests) if deployed on a real platform.
- Monitor upstream `pillow` releases for a fix to the previously logged transitive CVE.

---

## Security and Privacy

- **Zero PII in public repo:** `UserName`, `Email`, `TeacherName`, and `PaymentMethod` are excluded from `data/raw/`, `data/processed/`, `reports/`, and `app/app.py`.
- **Local raw exports ignored:** `/datasets/` is excluded in `.gitignore`.
- **Runtime guardrails:** `src/features.py` fails loudly if forbidden columns enter feature outputs; `app/app.py` escapes course metadata with `html.escape()` before rendering HTML cards.
- **Server config:** `.streamlit/config.toml` sets `enableXsrfProtection = true` and `gatherUsageStats = false`.
- **Secrets:** No API keys, tokens, or `.env` files are required or stored.

---

## Documentation and References

### Internal Project Docs

- [data/README.md](data/README.md) — dataset layout and privacy rules
- [docs/executive_summary.md](docs/executive_summary.md) — executive overview
- [docs/project_report.md](docs/project_report.md) · [docs/EduPro_Project_Report.docx](docs/EduPro_Project_Report.docx) — full project reports
- [docs/data_source_and_privacy.md](docs/data_source_and_privacy.md) — provenance and privacy boundaries
- [docs/decisions.md](docs/decisions.md) — fixed seed (`2026`), tier scope, and narrative choices
- [docs/state_review.md](docs/state_review.md) — baseline-to-current remediation log
- [docs/STATUS.md](docs/STATUS.md) — current project checkpoint
- [docs/release_preparation.md](docs/release_preparation.md) — release checklist and verified facts ledger
- [docs/references.md](docs/references.md) — official documentation references

### Official Technical References

- [scikit-learn Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [scikit-learn `silhouette_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [scikit-learn Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html)
- [scikit-learn `GaussianMixture`](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [pandas Documentation](https://pandas.pydata.org/docs/)

---

## License and Author

- **License:** This repository is **intentionally kept license-less**. No license grants reuse, redistribution, or derivative-work rights unless the owner explicitly adds one.
- **Author:** Vansh Kadia
- **Contact:** `[NEEDS INPUT]` (no public contact handle/email listed in repository; Git uses GitHub noreply address)
- **AI Assistance Disclosure:** Built with AI assistance; project decisions, direction, and verification reviewed by the author.

<a id="screenshots-and-assets-status"></a>

---

<div align="center">

**EduPro Student Course Recommendation System**

[Back to Top](#-edupro-student-course-recommendation-system) · [Results](#results-and-insights) · [Quick Start](#installation-and-quick-start) · [Privacy](#security-and-privacy)

</div>
