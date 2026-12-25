"""
EduPro - Stage 2: Legacy Data Audit
Run:  python scripts/01_data_audit.py [<path>] [<output_path>]
  <path> = an .xlsx with sheets Users/Teachers/Courses/Transactions
           OR a folder containing Users.*, Teachers.*, Courses.*, Transactions.* (.csv/.tsv/.txt)
Defaults to data/raw and reports/data_audit_report_stage2.txt relative to repo root.
"""
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import parse_transaction_dates

out = io.StringIO()


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.write(s + "\n")


def _read_delimited(file_path: Path) -> pd.DataFrame:
    sep = "\t" if file_path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(file_path, sep=sep, encoding="utf-8-sig")


def load(path: Path) -> dict[str, pd.DataFrame]:
    names = ["Users", "Teachers", "Courses", "Transactions"]
    d: dict[str, pd.DataFrame] = {}
    if path.is_file() and path.suffix.lower() in {".xlsx", ".xls"}:
        xl = pd.read_excel(path, sheet_name=None)
        for n in names:
            key = next((k for k in xl if k.strip().lower() == n.lower()), None)
            if key is not None:
                d[n] = xl[key]
    elif path.is_dir():
        for n in names:
            matches = sorted(
                p_item
                for p_item in path.iterdir()
                if p_item.is_file()
                and p_item.stem.lower() == n.lower()
                and p_item.suffix.lower() in {".csv", ".tsv", ".txt"}
            )
            if matches:
                d[n] = _read_delimited(matches[0])
    else:
        sys.exit(f"Input path does not exist: {path}")

    cleaned: dict[str, pd.DataFrame] = {}
    for name, df in d.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        df.columns = [str(c).strip() for c in df.columns]
        cleaned[name] = df.reset_index(drop=True)
    return cleaned


def basic(name: str, df: pd.DataFrame) -> None:
    p(f"\n===== {name} =====")
    p("shape:", df.shape)
    p("columns/dtypes:\n", df.dtypes.to_string())
    p("missing values:\n", df.isna().sum().to_string())
    p("fully duplicated rows:", int(df.duplicated().sum()))
    num = df.select_dtypes("number")
    if not num.empty:
        p("numeric summary:\n", num.describe().T.round(2).to_string())


def main(path: Path, output_path: Path) -> None:
    d = load(path)
    missing = [n for n in ["Users", "Courses", "Transactions"] if n not in d]
    if missing:
        sys.exit(f"Could not find: {missing}")
    required_columns = {
        "Users": {"UserID"},
        "Courses": {"CourseID", "CourseName", "CourseCategory", "CourseLevel", "CourseType"},
        "Transactions": {"UserID", "CourseID", "TransactionDate"},
    }
    for table_name, required in required_columns.items():
        absent = sorted(required.difference(d[table_name].columns))
        if absent:
            sys.exit(f"{table_name} is missing required columns: {absent}")

    for n, df in d.items():
        basic(n, df)

    u, c, t = d["Users"], d["Courses"], d["Transactions"]

    p("\n===== KEY CHECKS =====")
    for name, df, key in [("Users", u, "UserID"), ("Courses", c, "CourseID")]:
        p(f"{name}.{key} unique:", df[key].is_unique, "| duplicates:", int(df[key].duplicated().sum()))
    if "TransactionID" in t:
        p("Transactions.TransactionID unique:", t["TransactionID"].is_unique)
    if "Teachers" in d and "TeacherID" in d["Teachers"]:
        p("Teachers.TeacherID unique:", d["Teachers"]["TeacherID"].is_unique)

    # orphans
    p("orphan UserIDs in Transactions:", int((~t["UserID"].isin(u["UserID"])).sum()))
    p("orphan CourseIDs in Transactions:", int((~t["CourseID"].isin(c["CourseID"])).sum()))
    if "Teachers" in d and "TeacherID" in t and "TeacherID" in d["Teachers"]:
        p("orphan TeacherIDs in Transactions:", int((~t["TeacherID"].isin(d["Teachers"]["TeacherID"])).sum()))

    # dates
    t["TransactionDate"] = parse_transaction_dates(t["TransactionDate"])
    p("unparseable dates:", int(t["TransactionDate"].isna().sum()))
    p("date range:", t["TransactionDate"].min(), "->", t["TransactionDate"].max())
    p("transactions per month:\n", t["TransactionDate"].dt.to_period("M").value_counts().sort_index().to_string())

    # amount vs course price
    m = t.merge(c, on="CourseID", how="left")
    if "CoursePrice" in m and "Amount" in m:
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
    pop = (
        t["CourseID"]
        .value_counts()
        .rename("n")
        .to_frame()
        .join(c.drop_duplicates(subset="CourseID").set_index("CourseID")["CourseName"])
    )
    pop_sample = pop.iloc[[0, 1, 2, -3, -2, -1]] if len(pop) >= 6 else pop
    p("popularity: most/least enrolled courses\n", pop_sample.to_string())

    # demographics
    if "Age" in u:
        p("\nage distribution:\n", u["Age"].describe().round(2).to_string())
        p("minors (<18):", int((u["Age"] < 18).sum()))
    if "Gender" in u:
        p("gender:\n", u["Gender"].value_counts().to_string())

    # PII reminder
    pii = [x for x in ["UserName", "Email", "TeacherName", "PaymentMethod"] if x in u or x in d.get("Teachers", pd.DataFrame()) or x in t]
    p("\nPII/excluded columns to omit from modelling/app/paper:", pii)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(out.getvalue(), encoding="utf-8")
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    input_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw"
    output_arg = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reports" / "data_audit_report_stage2.txt"
    main(input_arg, output_arg)
