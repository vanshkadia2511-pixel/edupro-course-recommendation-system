"""
EduPro - Stage 3: Exploratory Data Analysis
Run:    python 02_eda.py data
Input:  data/Users.csv, Teachers.csv, Courses.csv, Transactions.csv
Output: reports/figures/*.png  and  reports/eda_summary.txt
"""
import os, sys, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
FIG = os.path.join("reports", "figures")
os.makedirs(FIG, exist_ok=True)
out = io.StringIO()
def p(*a):
    s = " ".join(str(x) for x in a); print(s); out.write(s + "\n")
def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), dpi=150); plt.close()
    p(f"  [saved figure] {name}")

# ---------- load & clean (decisions from Stage 2) ----------
u = pd.read_csv(f"{DATA}/Users.csv").drop(columns=["UserName", "Email"])   # PII out
c = pd.read_csv(f"{DATA}/Courses.csv").dropna(how="all")
t = pd.read_csv(f"{DATA}/Transactions.csv").dropna(how="all")
t["TransactionDate"] = pd.to_datetime(t["TransactionDate"], dayfirst=True)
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

p("\n===== 2. CATEGORY POPULARITY BY TIER =====")
cat_share = pd.crosstab(m["CourseCategory"], m["tier"], normalize="columns").mul(100).round(1)
p(cat_share.to_string())
chi = stats.chi2_contingency(pd.crosstab(m["CourseCategory"], m["tier"]))
p(f"chi-square category x tier: chi2={chi[0]:.1f}, dof={chi[2]}, p={chi[1]:.4f}")
cat_share.sort_values(TIERS[1]).plot.barh(figsize=(8, 6), color=[COL[x] for x in TIERS])
plt.xlabel("% of tier's enrolments"); plt.title("Category share of enrolments by tier")
plt.legend(loc="lower left", framealpha=1)
save("02_category_by_tier.png")

p("\n===== 3. LEVEL & TYPE BY TIER =====")
lvl = pd.crosstab(m["CourseLevel"], m["tier"], normalize="columns").mul(100).round(1)
typ = pd.crosstab(m["CourseType"], m["tier"], normalize="columns").mul(100).round(1)
p(lvl.to_string()); p(typ.to_string())
for name, tab in [("level", m["CourseLevel"]), ("type", m["CourseType"])]:
    r = stats.chi2_contingency(pd.crosstab(tab, m["tier"]))
    p(f"chi-square {name} x tier: chi2={r[0]:.1f}, p={r[1]:.4f}")
catalog_lvl = c["CourseLevel"].value_counts(normalize=True).mul(100).round(1)
p("catalogue level mix (%):\n" + catalog_lvl.to_string())
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
lvl.loc[["Beginner", "Intermediate", "Advanced"]].plot.bar(ax=ax[0], color=[COL[x] for x in TIERS], rot=0)
ax[0].set_ylabel("% of enrolments"); ax[0].set_title("Course level by tier")
typ.plot.bar(ax=ax[1], color=[COL[x] for x in TIERS], rot=0)
ax[1].set_title("Free vs Paid by tier")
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
p(f"Mann-Whitney age by tier: p={mw.pvalue:.4f}")
g = pd.crosstab(u["Gender"], u["tier"]); p(g.to_string())
p(f"chi-square gender x tier: p={stats.chi2_contingency(g)[1]:.4f}")
u["age_band"] = pd.cut(u["Age"], [14, 17, 22, 28, 35], labels=["15-17", "18-22", "23-28", "29-35"])
ag = pd.crosstab(m.merge(u[["UserID", "age_band"]], on="UserID")["age_band"], m["CourseCategory"], normalize="index")
p(f"chi-square age band x category (enrolments): p={stats.chi2_contingency(pd.crosstab(m.merge(u[['UserID','age_band']], on='UserID')['age_band'], m['CourseCategory']))[1]:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for tr in TIERS:
    ax[0].hist(u.loc[u.tier == tr, "Age"], bins=np.arange(14.5, 36.5, 1), alpha=.7, color=COL[tr], label=tr)
ax[0].set_xlabel("Age"); ax[0].legend(); ax[0].set_title("Age by tier")
pd.crosstab(u["tier"], u["Gender"], normalize="index").mul(100).plot.bar(ax=ax[1], rot=0)
ax[1].set_ylabel("%"); ax[1].set_title("Gender by tier")
save("06_demographics.png")

p("\n===== 7. TIME & PAYMENT METHOD =====")
monthly = t.groupby(t["TransactionDate"].dt.to_period("M")).size()
p(f"monthly enrolments: min={monthly.min()}, max={monthly.max()}, CV={monthly.std() / monthly.mean():.3f}")
pm = pd.crosstab(m["PaymentMethod"], m["tier"], normalize="columns").mul(100).round(1); p(pm.to_string())
p(f"chi-square payment x tier: p={stats.chi2_contingency(pd.crosstab(m['PaymentMethod'], m['tier']))[1]:.4f}")
p(f"chi-square payment x category: p={stats.chi2_contingency(pd.crosstab(m['PaymentMethod'], m['CourseCategory']))[1]:.4f}")
monthly.plot(figsize=(8, 3.5), marker="o"); plt.ylim(0, monthly.max() * 1.15)
plt.ylabel("Enrolments"); plt.title("Monthly enrolments, 2025")
save("07_monthly.png")

p("\n===== 8. IS THERE PREFERENCE SIGNAL? (shuffle test) =====")
# If learners pick courses at random, a recommender cannot beat chance.
# Compare observed behaviour with a null where each learner keeps their
# number of enrolments but the courses are drawn at random from the catalogue.
rng = np.random.default_rng(42)
course_cat = c.set_index("CourseID")["CourseCategory"]
course_lvl = c.set_index("CourseID")["CourseLevel"]
groups = m.groupby("UserID")["CourseID"].apply(list)
multi = groups[groups.str.len() >= 2]

def metrics(lists):
    div, top, same_lvl = [], [], []
    for courses in lists:
        cats = course_cat[courses].values
        vc = pd.Series(cats).value_counts()
        div.append(len(vc) / len(cats)); top.append(vc.iloc[0] / len(cats))
        lv = course_lvl[courses].value_counts(); same_lvl.append(lv.iloc[0] / len(courses))
    return np.mean(div), np.mean(top), np.mean(same_lvl)

obs = metrics(multi)
sims = np.array([metrics([list(rng.choice(c["CourseID"], len(x), replace=False)) for x in multi])
                 for _ in range(30)])
p(f"learners tested (>=2 enrolments): {len(multi)}")
for i, name in enumerate(["categories per enrolment (diversity)", "top-category share", "top-level share"]):
    z = (obs[i] - sims[:, i].mean()) / sims[:, i].std()
    p(f"{name:38s} observed={obs[i]:.3f}  random={sims[:, i].mean():.3f} +/- {sims[:, i].std():.3f}  z={z:+.1f}")
p("Interpretation: |z| < 2 means behaviour looks like random choice on that measure.")

p("\n===== 9. COURSE-PAIR STRUCTURE & LEVEL PROGRESSION =====")
# Do some courses get taken together more than chance (what collaborative filtering needs)?
ids = c["CourseID"].tolist(); idx = {k: i for i, k in enumerate(ids)}
popw = t["CourseID"].value_counts().reindex(ids).values.astype(float); popw /= popw.sum()
def co_spread(lists):
    M = np.zeros((60, 60))
    for s in lists:
        v = [idx[x] for x in s]
        for a in v:
            for b in v:
                if a != b: M[a, b] += 1
    return M[np.triu_indices(60, 1)].std()
obs_co = co_spread(multi)
null_co = [co_spread([rng.choice(ids, len(s), replace=False, p=popw) for s in multi]) for _ in range(20)]
p(f"spread of course-pair co-occurrence: observed={obs_co:.2f}  random={np.mean(null_co):.2f} +/- {np.std(null_co):.2f}  "
  f"z={(obs_co - np.mean(null_co)) / np.std(null_co):+.1f}  (strongly positive z = real pair structure)")
lvl_num = m.assign(L=m["CourseLevel"].map({"Beginner": 0, "Intermediate": 1, "Advanced": 2}))
lvl_num = lvl_num[lvl_num["UserID"].isin(multi.index)].sort_values(["UserID", "TransactionDate", "TransactionID"])
lvl_num["order"] = lvl_num.groupby("UserID").cumcount()
r_o = stats.spearmanr(lvl_num["order"], lvl_num["L"])
p(f"enrolment order vs course level: Spearman rho={r_o.statistic:.3f}, p={r_o.pvalue:.3f} "
  f"(positive = learners progress beginner -> advanced)")

with open(os.path.join("reports", "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write(out.getvalue())
print("\nSaved: reports/eda_summary.txt and reports/figures/")
