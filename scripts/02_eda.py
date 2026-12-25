"""
EduPro - Stage 3: Exploratory Data Analysis
Run:    python scripts/02_eda.py [data/raw]
Input:  Users.csv, Teachers.csv, Courses.csv, Transactions.csv
Output: reports/figures/*.png  and  reports/eda_summary.txt
"""
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import parse_transaction_dates

SEED = 2026
SHUFFLE_REPS = 500
COOCCURRENCE_REPS = 500

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
out = io.StringIO()


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.write(s + "\n")


def save(name):
    plt.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close()
    p(f"  [saved figure] {name}")


# ---------- load & clean (decisions from Stage 2) ----------
u = pd.read_csv(DATA / "Users.csv", encoding="utf-8-sig").drop(
    columns=["UserName", "Email"],
    errors="ignore",
)
c = pd.read_csv(DATA / "Courses.csv", encoding="utf-8-sig").dropna(how="all")
t = pd.read_csv(DATA / "Transactions.csv", encoding="utf-8-sig").dropna(how="all")
t["TransactionDate"] = parse_transaction_dates(t["TransactionDate"])
m = t.merge(c, on="CourseID").merge(u, on="UserID")

n_per_user = t.groupby("UserID").size().rename("n_enrol")
u = u.join(n_per_user, on="UserID")
u["tier"] = np.where(u["n_enrol"] >= 9, "Power (9-16)", "Light (1-4)")
m = m.merge(u[["UserID", "tier"]], on="UserID")
TIERS = ["Light (1-4)", "Power (9-16)"]
COL = {"Light (1-4)": "#4C78A8", "Power (9-16)": "#F58518"}

p("===== 1. ENROLMENTS PER USER =====")
p(u.groupby("tier")["n_enrol"].describe().round(2).to_string())
plt.figure(figsize=(8, 4))
for tr in TIERS:
    plt.hist(u.loc[u.tier == tr, "n_enrol"], bins=np.arange(0.5, 17.5, 1), color=COL[tr], label=tr)
plt.xlabel("Enrolments per learner"); plt.ylabel("Learners"); plt.legend()
plt.title("Enrolments per learner (note the empty 5-8 range)")
save("01_enrolments_per_user.png")

def cramers_v(table: pd.DataFrame) -> tuple[float, int, float, float]:
    chi2, p_val, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    min_dim = min(table.shape) - 1
    v = float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0
    return float(chi2), int(dof), float(p_val), v


p("\n===== 2. CATEGORY POPULARITY BY TIER =====")
cat_share = pd.crosstab(m["CourseCategory"], m["tier"], normalize="columns").mul(100).round(1)
p(cat_share.to_string())
chi2_cat, dof_cat, p_cat, v_cat = cramers_v(pd.crosstab(m["CourseCategory"], m["tier"]))
p(f"chi-square category x tier: chi2={chi2_cat:.1f}, dof={dof_cat}, V={v_cat:.3f}, p={p_cat:.4f} (uncorrected)")
cat_share.sort_values(TIERS[1]).plot.barh(figsize=(8.5, 6), color=[COL[x] for x in TIERS])
plt.xlabel("% of tier's enrolments"); plt.title("Category share of enrolments by tier")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
plt.tight_layout()
save("02_category_by_tier.png")

p("\n===== 3. LEVEL & TYPE BY TIER =====")
lvl = pd.crosstab(m["CourseLevel"], m["tier"], normalize="columns").mul(100).round(1)
typ = pd.crosstab(m["CourseType"], m["tier"], normalize="columns").mul(100).round(1)
p(lvl.to_string()); p(typ.to_string())
for name, tab in [("level", m["CourseLevel"]), ("type", m["CourseType"])]:
    chi2_val, _, p_val, v_val = cramers_v(pd.crosstab(tab, m["tier"]))
    p(f"chi-square {name} x tier: chi2={chi2_val:.1f}, V={v_val:.3f}, p={p_val:.4f} (uncorrected)")
catalog_lvl = c["CourseLevel"].value_counts(normalize=True).mul(100).round(1)
p("catalogue level mix (%):\n" + catalog_lvl.to_string())
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
lvl.loc[["Beginner", "Intermediate", "Advanced"]].plot.bar(
    ax=ax[0], color=[COL[x] for x in TIERS], rot=0, legend=False
)
ax[0].set_ylabel("% of enrolments"); ax[0].set_title("Course level by tier")
typ.plot.bar(ax=ax[1], color=[COL[x] for x in TIERS], rot=0, legend=False)
ax[1].set_title("Free vs Paid by tier")
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save("03_level_type_by_tier.png")

p("\n===== 4. SPEND =====")
spend = m.groupby("UserID").agg(total=("Amount", "sum"), paid_share=("CourseType", lambda s: (s == "Paid").mean()))
spend = spend.join(u.set_index("UserID")["tier"])
p(spend.groupby("tier")[["total", "paid_share"]].describe().round(2).T.to_string())
p(f"total revenue: {t['Amount'].sum():,.2f} | power-tier share: "
  f"{spend.loc[spend.tier == TIERS[1], 'total'].sum() / t['Amount'].sum() * 100:.1f}%")
plt.figure(figsize=(8, 4))
for tr in TIERS:
    plt.hist(spend.loc[spend.tier == tr, "paid_share"], bins=20, alpha=.7, color=COL[tr], label=tr)
plt.xlabel("Share of a learner's enrolments that are paid"); plt.ylabel("Learners"); plt.legend()
plt.title("Paid-course share per learner")
save("04_paid_share.png")

p("\n===== 5. RATING vs POPULARITY =====")
pop = t["CourseID"].value_counts().rename("enrolments").to_frame().join(c.set_index("CourseID"))
r_s = stats.spearmanr(pop["CourseRating"], pop["enrolments"])
r_p = stats.spearmanr(pop["CoursePrice"], pop["enrolments"])
p(f"Spearman rating vs enrolments: rho={r_s.statistic:.3f}, p={r_s.pvalue:.3f}")
p(f"Spearman price  vs enrolments: rho={r_p.statistic:.3f}, p={r_p.pvalue:.3f}")
p(f"enrolments per course: min={pop.enrolments.min()}, median={pop.enrolments.median():.0f}, max={pop.enrolments.max()}")
plt.figure(figsize=(7, 4))
plt.scatter(pop["CourseRating"], pop["enrolments"], c=np.where(pop["CourseType"] == "Paid", "#E45756", "#54A24B"))
plt.xlabel("Course rating"); plt.ylabel("Enrolments")
plt.title(f"Rating vs popularity (Spearman rho = {r_s.statistic:.2f}); red = paid, green = free")
save("05_rating_vs_popularity.png")

p("\n===== 6. DEMOGRAPHICS BY TIER =====")
p(u.groupby("tier")["Age"].describe().round(2).to_string())
mw = stats.mannwhitneyu(*[u.loc[u.tier == tr, "Age"] for tr in TIERS])
p(f"Mann-Whitney age by tier: p={mw.pvalue:.4f} (uncorrected)")
g = pd.crosstab(u["Gender"], u["tier"]); p(g.to_string())
_, _, p_gender, v_gender = cramers_v(g)
p(f"chi-square gender x tier: V={v_gender:.3f}, p={p_gender:.4f} (uncorrected)")
u["age_band"] = pd.cut(u["Age"], [14, 17, 22, 28, 35], labels=["15-17", "18-22", "23-28", "29-35"])
ag = pd.crosstab(m.merge(u[["UserID", "age_band"]], on="UserID")["age_band"], m["CourseCategory"])
_, _, p_age_cat, v_age_cat = cramers_v(ag)
p(f"chi-square age band x category (enrolments): V={v_age_cat:.3f}, p={p_age_cat:.4f} (uncorrected)")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
for tr in TIERS:
    ax[0].hist(u.loc[u.tier == tr, "Age"], bins=np.arange(14.5, 36.5, 1), alpha=.7, color=COL[tr], label=tr)
ax[0].set_xlabel("Age"); ax[0].set_ylabel("Learners"); ax[0].set_title("Age by tier")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
pd.crosstab(u["tier"], u["Gender"], normalize="index").mul(100).plot.bar(ax=ax[1], rot=0)
ax[1].set_ylabel("%"); ax[1].set_title("Gender by tier")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
fig.tight_layout()
save("06_demographics.png")

p("\n===== 7. TIME & PAYMENT METHOD =====")
monthly = t.groupby(t["TransactionDate"].dt.to_period("M")).size()
p(f"monthly enrolments: min={monthly.min()}, max={monthly.max()}, CV={monthly.std() / monthly.mean():.3f}")
if "PaymentMethod" in m.columns:
    pm = pd.crosstab(m["PaymentMethod"], m["tier"], normalize="columns").mul(100).round(1); p(pm.to_string())
    p(f"chi-square payment x tier: p={stats.chi2_contingency(pd.crosstab(m['PaymentMethod'], m['tier']))[1]:.4f}")
    p(f"chi-square payment x category: p={stats.chi2_contingency(pd.crosstab(m['PaymentMethod'], m['CourseCategory']))[1]:.4f}")
else:
    p("payment analysis skipped: PaymentMethod is excluded from public PII-safe data")
monthly.plot(figsize=(8, 3.5), marker="o"); plt.ylim(0, monthly.max() * 1.15)
plt.ylabel("Enrolments"); plt.title("Monthly enrolments, 2025")
save("07_monthly.png")

p("\n===== 8. IS THERE PREFERENCE SIGNAL? (shuffle test) =====")
# If learners pick courses at random, a recommender cannot beat chance.
# Compare observed behaviour with a null where each learner keeps their
# number of enrolments but the courses are drawn at random from the catalogue.
rng = np.random.default_rng(SEED)
ids = c["CourseID"].tolist()
idx = {k: i for i, k in enumerate(ids)}
n_courses = len(ids)
_, cat_codes = np.unique(c["CourseCategory"].to_numpy(), return_inverse=True)
_, lvl_codes = np.unique(c["CourseLevel"].to_numpy(), return_inverse=True)
n_cats = int(cat_codes.max()) + 1
n_lvls = int(lvl_codes.max()) + 1
groups = m.groupby("UserID")["CourseID"].apply(list)
multi = groups[groups.str.len() >= 2]
multi_idx = [[idx[course_id] for course_id in courses] for courses in multi]
lengths = np.array([len(items) for items in multi_idx], dtype=int)


def fast_metrics(course_lists):
    div_sum = 0.0
    top_cat_sum = 0.0
    top_lvl_sum = 0.0
    for items in course_lists:
        n_items = len(items)
        cc = np.bincount(cat_codes[items], minlength=n_cats)
        lc = np.bincount(lvl_codes[items], minlength=n_lvls)
        div_sum += np.count_nonzero(cc) / n_items
        top_cat_sum += cc.max() / n_items
        top_lvl_sum += lc.max() / n_items
    count = len(course_lists)
    return div_sum / count, top_cat_sum / count, top_lvl_sum / count


obs = np.array(fast_metrics(multi_idx))
sims = np.empty((SHUFFLE_REPS, 3), dtype=float)
for rep in range(SHUFFLE_REPS):
    draws = [rng.choice(n_courses, size=length, replace=False) for length in lengths]
    sims[rep] = fast_metrics(draws)

p(f"seed: {SEED} | shuffle repetitions: {SHUFFLE_REPS} | learners tested (>=2 enrolments): {len(multi)}")
for i, name in enumerate(["categories per enrolment (diversity)", "top-category share", "top-level share"]):
    diff = obs[i] - sims[:, i].mean()
    z = diff / sims[:, i].std()
    emp_p = (np.sum(np.abs(sims[:, i] - sims[:, i].mean()) >= abs(diff)) + 1) / (SHUFFLE_REPS + 1)
    p(
        f"{name:38s} observed={obs[i]:.3f}  random={sims[:, i].mean():.3f} +/- {sims[:, i].std():.3f}  "
        f"diff={diff:+.4f}  z={z:+.2f}  emp_p={emp_p:.4f} (uncorrected)"
    )
p("Interpretation: |z| < 2 means behaviour looks like random choice on that measure.")

p("\n===== 9. COURSE-PAIR STRUCTURE & LEVEL PROGRESSION =====")
# Do some courses get taken together more than chance (what collaborative filtering needs)?
popw = t["CourseID"].value_counts().reindex(ids, fill_value=0).to_numpy(dtype=float)
popw /= popw.sum()
tri_r, tri_c = np.triu_indices(n_courses, 1)


def co_spread(course_lists):
    co_matrix = np.zeros((n_courses, n_courses), dtype=np.int32)
    for items in course_lists:
        arr = np.asarray(items, dtype=np.int32)
        if len(arr) >= 2:
            co_matrix[np.ix_(arr, arr)] += 1
    return float(co_matrix[tri_r, tri_c].std())


obs_co = co_spread(multi_idx)
null_co = np.array(
    [
        co_spread([rng.choice(n_courses, size=length, replace=False, p=popw) for length in lengths])
        for _ in range(COOCCURRENCE_REPS)
    ]
)
co_z = (obs_co - null_co.mean()) / null_co.std()
co_emp_p = (np.sum(np.abs(null_co - null_co.mean()) >= abs(obs_co - null_co.mean())) + 1) / (COOCCURRENCE_REPS + 1)
p(
    f"seed: {SEED} | pair repetitions: {COOCCURRENCE_REPS} | "
    f"spread of course-pair co-occurrence: observed={obs_co:.2f}  "
    f"random={null_co.mean():.2f} +/- {null_co.std():.2f}  "
    f"z={co_z:+.2f}  emp_p={co_emp_p:.4f} (uncorrected; strongly positive z = real pair structure)"
)
lvl_num = m.assign(L=m["CourseLevel"].map({"Beginner": 0, "Intermediate": 1, "Advanced": 2}))
sort_cols = ["UserID", "TransactionDate"]
if "TransactionID" in lvl_num.columns:
    sort_cols.append("TransactionID")
lvl_num = lvl_num[lvl_num["UserID"].isin(multi.index)].sort_values(sort_cols, kind="stable")
lvl_num["order"] = lvl_num.groupby("UserID").cumcount()
r_o = stats.spearmanr(lvl_num["order"], lvl_num["L"])
p(f"enrolment order vs course level: Spearman rho={r_o.statistic:.3f}, p={r_o.pvalue:.3f} "
  f"(positive = learners progress beginner -> advanced)")

report_path = ROOT / "reports" / "eda_summary.txt"
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(out.getvalue(), encoding="utf-8")
print(f"\nSaved: {report_path.relative_to(ROOT)} and reports/figures/")
