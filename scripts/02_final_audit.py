import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import parse_transaction_dates

RAW = ROOT / "data" / "raw"
REPORT = ROOT / "reports" / "data_audit_report.txt"
PROCESSED = ROOT / "data" / "processed"


def main() -> None:
    users = pd.read_csv(RAW / "Users.csv", encoding="utf-8-sig")
    courses = pd.read_csv(RAW / "Courses.csv", encoding="utf-8-sig")
    transactions = pd.read_csv(RAW / "Transactions.csv", encoding="utf-8-sig")
    teachers = pd.read_csv(RAW / "Teachers.csv", encoding="utf-8-sig")

    transactions["TransactionDate"] = parse_transaction_dates(
        transactions["TransactionDate"]
    )

    lines = ["EduPro final data audit", ""]
    lines.append("Row counts")
    lines.append(f"Users: {len(users)}")
    lines.append(f"Courses: {len(courses)}")
    lines.append(f"Transactions: {len(transactions)}")
    lines.append(f"Teachers: {len(teachers)}")

    frames = {
        "Users": (users, "UserID"),
        "Courses": (courses, "CourseID"),
        "Transactions": (transactions, "TransactionID"),
        "Teachers": (teachers, "TeacherID"),
    }
    lines.extend(["", "Integrity checks"])
    for name, (frame, key) in frames.items():
        lines.append(
            f"{name}: missing={int(frame.isna().sum().sum())}; "
            f"duplicates={int(frame.duplicated().sum())}; {key}_unique={frame[key].is_unique}"
        )

    lines.append(
        f"Orphan users: {int((~transactions['UserID'].isin(users['UserID'])).sum())}"
    )
    lines.append(
        f"Orphan courses: {int((~transactions['CourseID'].isin(courses['CourseID'])).sum())}"
    )
    lines.append(
        f"Orphan teachers: {int((~transactions['TeacherID'].isin(teachers['TeacherID'])).sum())}"
    )
    lines.append(
        f"Unparseable dates: {int(transactions['TransactionDate'].isna().sum())}"
    )
    lines.append(
        f"Date range: {transactions['TransactionDate'].min().date()} to "
        f"{transactions['TransactionDate'].max().date()}"
    )

    merged = transactions.merge(courses, on="CourseID", how="left")
    lines.extend(["", "Amount and course consistency"])
    lines.append(
        f"Amount mismatches: {int((merged['Amount'] - merged['CoursePrice']).abs().gt(0.01).sum())}"
    )
    lines.append(
        f"Free rows with Amount>0: {int(((merged['CourseType'] == 'Free') & (merged['Amount'] > 0)).sum())}"
    )
    lines.append(
        f"Paid rows with Amount=0: {int(((merged['CourseType'] == 'Paid') & (merged['Amount'] == 0)).sum())}"
    )

    enrolments = transactions.groupby("UserID").size()
    lines.extend(["", "Learner density"])
    lines.append(f"Users with exactly 1 enrolment: {int((enrolments == 1).sum())}")
    lines.append(f"Users with 2-4 enrolments: {int(enrolments.between(2, 4).sum())}")
    lines.append(f"Users with 9-16 enrolments: {int(enrolments.between(9, 16).sum())}")
    lines.append(f"Users with 5-8 enrolments: {int(enrolments.between(5, 8).sum())}")
    lines.append(f"Users with 2+ enrolments: {int((enrolments >= 2).sum())}")
    lines.append(f"Repeat user-course pairs: {int(transactions.duplicated(['UserID', 'CourseID']).sum())}")

    lines.extend(["", "Known catalogue anomalies"])
    deep_learning = courses[courses["CourseName"].eq("Deep Learning")]
    lines.append("Deep Learning: " + "; ".join(
        f"{row.CourseID} | {row.CourseCategory} | {row.CourseType} | {row.CoursePrice}"
        for row in deep_learning.itertuples()
    ))
    nlp = courses[courses["CourseName"].eq("Natural Language Processing")]
    lines.append("Natural Language Processing: " + "; ".join(
        f"{row.CourseID} | {row.CourseCategory}"
        for row in nlp.itertuples()
    ))
    title_level_mismatches = courses.loc[
        (
            courses["CourseName"].str.contains(r"\bBeginner(?:s)?\b", case=False, na=False)
            & courses["CourseLevel"].ne("Beginner")
        )
        | (
            courses["CourseName"].str.contains(r"\bAdvanced\b", case=False, na=False)
            & courses["CourseLevel"].ne("Advanced")
        )
        | (
            courses["CourseName"].str.contains(r"\bIntermediate\b", case=False, na=False)
            & courses["CourseLevel"].ne("Intermediate")
        )
    ]
    lines.append(
        "Title-vs-level mismatches: "
        + "; ".join(
            f"{row.CourseID} | {row.CourseName} | {row.CourseLevel}"
            for row in title_level_mismatches.itertuples()
        )
    )

    suspicious_paid = courses[
        (courses["CourseType"] == "Paid") & (courses["CoursePrice"] < 5)
    ]
    lines.append(
        "Paid courses below 5: " + "; ".join(
            f"{row.CourseID} | {row.CourseName} | {row.CoursePrice}"
            for row in suspicious_paid.itertuples()
        )
    )

    minor_count = int(users["Age"].lt(18).sum())
    lines.extend(["", "Demographics"])
    lines.append(f"Users aged 15-17: {minor_count}")

    catalogue_keys = courses.set_index("CourseID")["CourseCategory"]
    matches = transactions.merge(catalogue_keys.rename("CourseCategory"), left_on="CourseID", right_index=True)
    teacher_keys = teachers.set_index("TeacherID")[["Expertise"]]
    matches = matches.merge(teacher_keys, left_on="TeacherID", right_index=True, how="left")
    teacher_category_match = float((matches["Expertise"] == matches["CourseCategory"]).mean())
    lines.append(f"Teacher expertise matching course category: {teacher_category_match:.3f}")

    lines.extend(["", "PII handling"])
    lines.append("Excluded from final outputs: UserName, Email, TeacherName, PaymentMethod")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    users[["UserID", "Age", "Gender"]].to_csv(PROCESSED / "Users.csv", index=False)

    print(f"Saved: {REPORT.relative_to(ROOT)}")
    print(f"Saved: {(PROCESSED / 'Users.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
