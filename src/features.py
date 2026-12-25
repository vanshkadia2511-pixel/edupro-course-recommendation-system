from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

LEVEL_SCORE = {"Beginner": 0.0, "Intermediate": 1.0, "Advanced": 2.0}
FORBIDDEN_COLUMNS = {"UserName", "Email", "TeacherID", "TeacherName", "PaymentMethod"}


def parse_transaction_dates(values: pd.Series) -> pd.Series:
    """Parse transaction dates strictly per format, handling ISO datetimes and mixed inputs."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors="coerce")
    cleaned = values.astype("string").str.strip()
    non_null = cleaned.dropna()
    if non_null.empty:
        return pd.to_datetime(values, errors="coerce")
    if non_null.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$").all():
        return pd.to_datetime(cleaned, format="%d/%m/%Y", errors="coerce")
    if non_null.str.match(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?$").all():
        return pd.to_datetime(cleaned, format="ISO8601", errors="coerce")

    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    iso_mask = cleaned.str.match(
        r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?$", na=False
    )
    dmy_mask = cleaned.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$", na=False)
    other_mask = cleaned.notna() & ~iso_mask & ~dmy_mask
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(
            cleaned.loc[iso_mask], format="ISO8601", errors="coerce"
        )
    if dmy_mask.any():
        parsed.loc[dmy_mask] = pd.to_datetime(
            cleaned.loc[dmy_mask], format="%d/%m/%Y", errors="coerce"
        )
    if other_mask.any():
        parsed.loc[other_mask] = pd.to_datetime(
            cleaned.loc[other_mask], dayfirst=True, errors="coerce"
        )
    return parsed


def enrollment_frequency(enrolment_count: pd.Series, span_days: pd.Series) -> pd.Series:
    """Return enrolments per 30-day interval, using one month for zero-span histories."""
    return (enrolment_count / (span_days.fillna(0).clip(lower=30) / 30)).round(4)


def learning_depth_index(level_values: pd.Series) -> float:
    """Return OLS linear slope of chronological course levels.

    Uses Beginner=0, Intermediate=1 and Advanced=2 across enrolment order so all
    intermediate courses contribute (unlike mean consecutive differences, which
    telescope to (last - first) / (n - 1)) and preserves chronological spacing
    if any level label is missing or unrecognized. This is a descriptive
    progression signal, not evidence of actual mastery.
    """
    mapped = level_values.map(LEVEL_SCORE).to_numpy(dtype=float)
    valid = ~np.isnan(mapped)
    if int(valid.sum()) < 2:
        return 0.0
    positions = np.arange(len(mapped), dtype=float)[valid]
    levels = mapped[valid]
    centered_x = positions - positions.mean()
    denom = float(np.dot(centered_x, centered_x))
    if denom == 0.0:
        return 0.0
    return float(np.dot(centered_x, levels - levels.mean()) / denom)


def learning_depth_ratio(level_values: pd.Series) -> float:
    """Return bounded Advanced / (Beginner + Advanced) ratio matching client brief.

    0.0 = only Beginner (or no Beginner/Advanced enrolments);
    0.5 = equal mix of Beginner and Advanced;
    1.0 = only Advanced.
    """
    cleaned = level_values.dropna().astype(str)
    beginner = int((cleaned == "Beginner").sum())
    advanced = int((cleaned == "Advanced").sum())
    total = beginner + advanced
    if total == 0:
        return 0.0
    return round(float(advanced / total), 4)


def _top_label_or_tie(shares: pd.DataFrame, prefix: str) -> pd.Series:
    """Return the unique highest-share label, or 'Tie' when multiple labels tie."""
    max_share = shares.max(axis=1)
    tie_count = shares.eq(max_share, axis=0).sum(axis=1)
    top = shares.idxmax(axis=1).str.replace(prefix, "", regex=False)
    return top.where(tie_count.eq(1), "Tie")


def build_features(raw_dir: Path | str = RAW) -> pd.DataFrame:
    """Build a PII-free learner feature table from raw project data."""
    raw_dir = Path(raw_dir)
    users = pd.read_csv(raw_dir / "Users.csv", encoding="utf-8-sig")
    courses = pd.read_csv(raw_dir / "Courses.csv", encoding="utf-8-sig")
    transactions = pd.read_csv(raw_dir / "Transactions.csv", encoding="utf-8-sig")

    transactions["TransactionDate"] = parse_transaction_dates(
        transactions["TransactionDate"]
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
    sort_cols = ["UserID", "TransactionDate"]
    if "TransactionID" in enrolled.columns:
        sort_cols.append("TransactionID")
    enrolled = enrolled.sort_values(sort_cols, kind="stable")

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
    activity["enrollment_frequency"] = enrollment_frequency(
        activity["enrolment_count"],
        activity["activity_span_days"],
    )

    course_mix = enrolled.groupby("UserID").agg(
        distinct_courses=("CourseID", "nunique"),
        paid_share=("CourseType", lambda values: (values == "Paid").mean()),
        category_diversity=("CourseCategory", "nunique"),
        average_course_rating=("CourseRating", "mean"),
    )
    course_mix["average_courses_per_category"] = (
        course_mix["distinct_courses"] / course_mix["category_diversity"].clip(lower=1)
    ).round(4)

    category_counts = pd.crosstab(enrolled["UserID"], enrolled["CourseCategory"])
    category_counts = category_counts.div(category_counts.sum(axis=1), axis=0)
    category_counts.columns = [f"category_share_{name}" for name in category_counts.columns]
    preferred_category = _top_label_or_tie(category_counts, "category_share_")

    level_counts = pd.crosstab(enrolled["UserID"], enrolled["CourseLevel"])
    level_counts = level_counts.div(level_counts.sum(axis=1), axis=0)
    level_counts.columns = [f"level_share_{name}" for name in level_counts.columns]
    preferred_level = _top_label_or_tie(level_counts, "level_share_")

    depth = enrolled.groupby("UserID", sort=False)["CourseLevel"].agg(
        learning_depth_index
    )
    depth.name = "learning_depth_index"

    depth_ratio = enrolled.groupby("UserID", sort=False)["CourseLevel"].agg(
        learning_depth_ratio
    )
    depth_ratio.name = "learning_depth_ratio"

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
        .join(depth_ratio, how="left")
    )

    zero_activity_columns = [
        "enrolment_count",
        "total_spend",
        "average_spend",
        "distinct_courses",
        "paid_share",
        "activity_span_days",
        "enrollment_frequency",
        "category_diversity",
        "average_courses_per_category",
        "average_course_rating",
        "learning_depth_index",
        "learning_depth_ratio",
    ]
    features[zero_activity_columns] = features[zero_activity_columns].fillna(0)
    features[category_counts.columns] = features[category_counts.columns].fillna(0)
    features[level_counts.columns] = features[level_counts.columns].fillna(0)

    features = features.reset_index()
    forbidden_present = FORBIDDEN_COLUMNS.intersection(features.columns)
    if forbidden_present:
        raise ValueError(
            f"PII or excluded fields entered feature table: {sorted(forbidden_present)}"
        )

    return features


if __name__ == "__main__":
    output = ROOT / "data" / "processed" / "learner_features.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    build_features().to_csv(output, index=False)
    print(f"Saved: {output.relative_to(ROOT)}")
