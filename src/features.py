from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def build_features(raw_dir: Path | str = RAW) -> pd.DataFrame:
    """Build a PII-free learner feature table from raw project data."""
    raw_dir = Path(raw_dir)
    users = pd.read_csv(raw_dir / "Users.csv")
    courses = pd.read_csv(raw_dir / "Courses.csv")
    transactions = pd.read_csv(raw_dir / "Transactions.csv")

    transactions["TransactionDate"] = pd.to_datetime(
        transactions["TransactionDate"], dayfirst=True, errors="coerce"
    )
    enrolled = transactions.merge(
        courses[
            [
                "CourseID",
                "CourseCategory",
                "CourseLevel",
                "CourseType",
                "CoursePrice",
                "CourseRating",
            ]
        ],
        on="CourseID",
        how="left",
    )

    activity = transactions.groupby("UserID").agg(
        enrolment_count=("TransactionID", "size"),
        first_enrolment=("TransactionDate", "min"),
        last_enrolment=("TransactionDate", "max"),
        total_spend=("Amount", "sum"),
        average_spend=("Amount", "mean"),
    )
    activity["activity_span_days"] = (
        activity["last_enrolment"] - activity["first_enrolment"]
    ).dt.days
    activity["enrollment_frequency"] = (
        activity["enrolment_count"] /
        activity["activity_span_days"].clip(lower=30).mul(1 / 30)
    ).round(4)

    course_mix = enrolled.groupby("UserID").agg(
        distinct_courses=("CourseID", "nunique"),
        paid_share=("CourseType", lambda values: (values == "Paid").mean()),
        advanced_share=("CourseLevel", lambda values: (values == "Advanced").mean()),
        category_diversity=("CourseCategory", "nunique"),
        average_course_rating=("CourseRating", "mean"),
    )
    course_mix["average_courses_per_category"] = (
        course_mix["distinct_courses"] / course_mix["category_diversity"].clip(lower=1)
    ).round(4)

    category_counts = pd.crosstab(enrolled["UserID"], enrolled["CourseCategory"])
    category_counts = category_counts.div(category_counts.sum(axis=1), axis=0)
    category_counts.columns = [f"category_share_{name}" for name in category_counts.columns]
    preferred_category = category_counts.idxmax(axis=1).str.replace(
        "category_share_", "", regex=False
    )

    level_counts = pd.crosstab(enrolled["UserID"], enrolled["CourseLevel"])
    level_counts = level_counts.div(level_counts.sum(axis=1), axis=0)
    level_counts.columns = [f"level_share_{name}" for name in level_counts.columns]
    preferred_level = level_counts.idxmax(axis=1).str.replace(
        "level_share_", "", regex=False
    )

    depth = enrolled.groupby("UserID")["CourseLevel"].agg(
        lambda values: (
            (values == "Advanced").sum() + 1
        ) / ((values == "Beginner").sum() + 1)
    )
    depth.name = "learning_depth_index"

    features = (
        users[["UserID", "Age", "Gender"]]
        .set_index("UserID")
        .join(activity, how="left")
        .join(course_mix, how="left")
        .join(category_counts, how="left")
        .join(level_counts, how="left")
        .join(preferred_category.rename("preferred_category"), how="left")
        .join(preferred_level.rename("preferred_level"), how="left")
        .join(depth, how="left")
    )

    zero_activity_columns = [
        "enrolment_count",
        "total_spend",
        "average_spend",
        "distinct_courses",
        "paid_share",
        "advanced_share",
        "activity_span_days",
        "enrollment_frequency",
        "category_diversity",
        "average_course_rating",
        "learning_depth_index",
    ]
    features[zero_activity_columns] = features[zero_activity_columns].fillna(0)
    features[category_counts.columns] = features[category_counts.columns].fillna(0)
    features[level_counts.columns] = features[level_counts.columns].fillna(0)

    features = features.reset_index()
    forbidden = {"UserName", "Email", "TeacherID", "PaymentMethod"}
    forbidden_present = forbidden.intersection(features.columns)
    if forbidden_present:
        raise ValueError(f"PII or excluded fields entered feature table: {sorted(forbidden_present)}")

    return features


if __name__ == "__main__":
    output = ROOT / "data" / "processed" / "learner_features.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    build_features().to_csv(output, index=False)
    print(f"Saved: {output.relative_to(ROOT)}")
