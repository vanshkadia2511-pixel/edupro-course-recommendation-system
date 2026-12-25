# EduPro Executive Summary — Government & Public-Sector Stakeholder Brief

**Context:** Prepared for **EduPro Student Course Recommendation System** review under the client brief referencing **Unified Mentor** and **Toronto Government Parks, Forestry & Recreation** public-sector personalization framing. *(No endorsement, live deployment, or internal government data from the City of Toronto is claimed or used.)*

---

## 1. Plain-Language Purpose

Public learning and recreation platforms serve diverse residents — explorers trying introductory programs, specialists deepening one subject, and career-focused learners pursuing certifications. One-size-fits-all recommendations leave residents scrolling through irrelevant options.

EduPro demonstrates how a public-facing platform can organize learner patterns, protect privacy, recommend relevant next courses, and **be honest when historical data is too weak for strong personalization**.

---

## 2. Key Verified Findings (`3,000` learners · `60` courses · `10,000` transactions)

| Finding | Verified Number | Plain-Language Meaning for Stakeholders |
| :--- | :--- | :--- |
| **Data quality** | `0` missing, `0` duplicates, `0` orphan IDs (`2025-01-01` to `2025-12-30`) | Clean baseline records, though **catalogue metadata needs cleanup** (2 duplicate titles, 2 title-vs-level mismatches, 1 paid course priced at `0.78`). |
| **Sparse participation** | `1,620 / 3,000` (`54.0%`) took **only 1 course** | More than half of learners have insufficient history for personal profiling — they must receive a transparent popularity fallback, not a confident "personal" claim. |
| **Activity concentration** | `454` power learners (`9–16` courses, `15.1%`) generate **`62.2%` of revenue** | Engagement is highly concentrated, with a complete gap in the `5–8` course range. |
| **Equity & demographics** | Age `p = 0.923`; gender `V = 0.000`, `p = 1.000` | Light vs. power participation is **not** driven by age or gender. Adding one-hot `Gender` to clustering reduced cluster separation (`0.109 → 0.094`), supporting non-demographic modeling. |
| **Descriptive segments (`k=3`)** | Core silhouette **`0.109`** (Agglomerative `0.101`, mean seed ARI `0.991`) | Segments reflect **free/low-spend occasional (`40.7%`)**, **paid occasional (`26.5%`)**, and **high-activity repeat (`32.8%`)** patterns — useful for descriptive reporting, **not** fixed resident personas. |
| **Weak preference signal** | Category-diversity shuffle `z = -1.47` (`p = 0.150`); top-category `z = +1.14` (`p = 0.250`) | Historical choices in this synthetic dataset are close to random, limiting how far any algorithm can personalize. |
| **Offline recommendation accuracy (`n = 766`)** | Leak-free hit@10: Random `19.5%`, Rating `17.5%`, Popularity `20.4%`, Category `21.7%`, **Content + Pop + Rating `22.5%`** | Multi-factor content + popularity + rating scoring gave the highest leak-free cutoff-10 hit rate, but cutoff-5 favored Popularity (`11.4%` vs `10.4%`), Category vs. Popularity was not statistically significant (`p = 0.529`), and 4/4 calendar splits were negative for category-only ranking. |

> **Governance note on leakage:** A descriptive `Full Hybrid (Cluster + Content + Similar + Rating)` run reached `25.2%` hit@10, but it uses full-dataset clusters/profiles and is **not** strictly leak-free. Public decisions should rely only on the leak-free benchmarks above or live pilot A/B testing.

---

## 3. Privacy, Fairness & Youth-Safety Safeguards

- **Zero PII exposed:** `UserName`, `Email`, `TeacherName`, and `PaymentMethod` are excluded from public data, features, reports, and the live Streamlit dashboard.
- **Minors awareness:** **`433` of `3,000` learners (`14.4%`) are aged `15–17`**. Any public-sector rollout involving youth should enforce explicit guardian-consent, data-minimization, and non-profiling policies.
- **No black-box labels:** Course recommendations include plain-English **"Why recommended"** score breakdowns, **`Low confidence`** labels for sparse users, and metadata warnings for mismatched course titles/levels (`CR00004`, `CR00053`).
- **Non-demographic segmentation:** Default clustering excludes `Gender` and prevents alphabetical tie bias (`1,015/1,380` category ties and `554/1,380` level ties explicitly labelled `"Tie"`).

---

## 4. Practical Recommendations for Public-Sector Adoption

1. **Pilot before automating:** Use confidence-aware popularity + content/level/type matching as an **advisory discovery tool**, not automated program assignment.
2. **Fix catalogue metadata first:** Standardize duplicate titles (`Deep Learning`, `Natural Language Processing`), mismatched levels (`CR00004`, `CR00053`), and suspicious pricing (`CR00028` = `0.78`) before trusting learning-path stages.
3. **Collect richer, consent-based feedback:** Track voluntary topic interests, session completion, and post-course satisfaction (anonymous aggregates) before investing in heavier ML models.
4. **Measure real outcomes with a controlled pilot:** Offline `engagement_lift_proxy` is only a category-overlap metric (not real engagement lift). Run a small opt-in pilot measuring click-through, enrolment, and completion rates.

---

## 5. Limitations & Evidence Boundary

- Underlying dataset is described in `docs/data_source_and_privacy.md` as **synthetic**; findings cannot be assumed to represent live municipal learners.
- No live database, user authentication, completion logs, or A/B test outcomes exist in this prototype.
- Built with AI assistance; project decisions, governance checks, and verification reviewed by **Vansh Kadia**.
