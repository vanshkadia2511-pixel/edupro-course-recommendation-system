"""
EduPro - Stage 2: Data Audit
Run:  python 01_data_audit.py  <path>
  <path> = an .xlsx with sheets Users/Teachers/Courses/Transactions
           OR a folder containing Users.*, Teachers.*, Courses.*, Transactions.* (.csv/.tsv/.txt)
Output: prints a report and saves it to data_audit_report.txt
"""
import sys, io, glob, os
import pandas as pd

out = io.StringIO()
def p(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.write(s + "\n")

def load(path):
    names = ["Users", "Teachers", "Courses", "Transactions"]
    d = {}
    if os.path.isfile(path) and path.lower().endswith((".xlsx", ".xls")):
        xl = pd.read_excel(path, sheet_name=None)
        for n in names:
            key = next((k for k in xl if k.strip().lower() == n.lower()), None)
            if key is not None:
                d[n] = xl[key]
    else:
        for n in names:
            f = [x for x in glob.glob(os.path.join(path, f"{n}.*")) + glob.glob(os.path.join(path, f"{n.lower()}.*"))]
            if f:
                d[n] = pd.read_csv(f[0], sep=None, engine="python")
    for n, df in d.items():
        df.dropna(how="all", inplace=True)          # trailing blank rows
        df.dropna(axis=1, how="all", inplace=True)  # blank columns
        df.columns = [c.strip() for c in df.columns]
        df.reset_index(drop=True, inplace=True)
    return d

def basic(name, df):
    p(f"\n===== {name} =====")
    p("shape:", df.shape)
    p("columns/dtypes:\n", df.dtypes.to_string())
    p("missing values:\n", df.isna().sum().to_string())
    p("fully duplicated rows:", int(df.duplicated().sum()))
    num = df.select_dtypes("number")
    if not num.empty:
        p("numeric summary:\n", num.describe().T.round(2).to_string())

def main(path):
    d = load(path)
    missing = [n for n in ["Users", "Courses", "Transactions"] if n not in d]
    if missing:
        sys.exit(f"Could not find: {missing}")
    for n, df in d.items():
        basic(n, df)

    u, c, t = d["Users"], d["Courses"], d["Transactions"]

    p("\n===== KEY CHECKS =====")
    for name, df, key in [("Users", u, "UserID"), ("Courses", c, "CourseID")]:
        p(f"{name}.{key} unique:", df[key].is_unique, "| duplicates:", int(df[key].duplicated().sum()))
    if "TransactionID" in t:
        p("Transactions.TransactionID unique:", t["TransactionID"].is_unique)
    if "Teachers" in d:
        p("Teachers.TeacherID unique:", d["Teachers"]["TeacherID"].is_unique)

    # orphans
    p("orphan UserIDs in Transactions:", int((~t["UserID"].isin(u["UserID"])).sum()))
    p("orphan CourseIDs in Transactions:", int((~t["CourseID"].isin(c["CourseID"])).sum()))
    if "Teachers" in d and "TeacherID" in t:
        p("orphan TeacherIDs in Transactions:", int((~t["TeacherID"].isin(d["Teachers"]["TeacherID"])).sum()))

    # dates: source looks like dd/m/yyyy -> must parse day-first
    t["TransactionDate"] = pd.to_datetime(t["TransactionDate"], dayfirst=True, errors="coerce")
    p("unparseable dates:", int(t["TransactionDate"].isna().sum()))
    p("date range:", t["TransactionDate"].min(), "->", t["TransactionDate"].max())
    p("transactions per month:\n", t["TransactionDate"].dt.to_period("M").value_counts().sort_index().to_string())

    # amount vs course price
    m = t.merge(c, on="CourseID", how="left")
    if "CoursePrice" in m:
        bad = m[(m["Amount"] - m["CoursePrice"]).abs() > 0.01]
        p("rows where Amount != CoursePrice:", len(bad))
        p("free-course rows with Amount>0:", int(((m["CourseType"] == "Free") & (m["Amount"] > 0)).sum()))
        p("paid-course rows with Amount==0:", int(((m["CourseType"] == "Paid") & (m["Amount"] == 0)).sum()))
        p("Paid courses with price < 5 (suspicious):\n",
          c[(c["CourseType"] == "Paid") & (c["CoursePrice"] < 5)][["CourseID", "CourseName", "CoursePrice"]].to_string())

    # repeat enrolments
    dup_pairs = int(t.duplicated(["UserID", "CourseID"]).sum())
    p("repeat (UserID, CourseID) pairs:", dup_pairs)

    # learner activity
    per_user = t.groupby("UserID").size()
    p("users with >=1 transaction:", per_user.shape[0], "of", len(u))
    p("users with NO transactions:", int((~u["UserID"].isin(t["UserID"])).sum()))
    p("transactions per user:\n", per_user.describe().round(2).to_string())
    p("users with exactly 1 enrolment:", int((per_user == 1).sum()), "(sparse - affects clustering/recs)")

    # course catalogue sanity
    p("\ncourses per category:\n", c["CourseCategory"].value_counts().to_string())
    p("level x type:\n", pd.crosstab(c["CourseLevel"], c["CourseType"]).to_string())
    dn = c[c.duplicated("CourseName", keep=False)].sort_values("CourseName")
    p("duplicate CourseName across categories:\n", dn[["CourseID", "CourseName", "CourseCategory"]].to_string())
    p("popularity: most/least enrolled courses\n",
      t["CourseID"].value_counts().rename("n").to_frame().join(c.set_index("CourseID")["CourseName"])
      .iloc[[0, 1, 2, -3, -2, -1]].to_string())

    # demographics
    if "Age" in u:
        p("\nage distribution:\n", u["Age"].describe().round(2).to_string())
        p("minors (<18):", int((u["Age"] < 18).sum()))
    if "Gender" in u:
        p("gender:\n", u["Gender"].value_counts().to_string())

    # PII reminder
    pii = [x for x in ["UserName", "Email"] if x in u]
    p("\nPII columns to EXCLUDE from modelling/app/paper:", pii)

    with open("data_audit_report.txt", "w", encoding="utf-8") as f:
        f.write(out.getvalue())
    print("\nSaved: data_audit_report.txt")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
