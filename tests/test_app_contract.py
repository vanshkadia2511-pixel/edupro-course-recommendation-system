from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_app_uses_evaluated_category_ranking_by_default():
    app_source = (ROOT / "app" / "app.py").read_text(encoding="utf-8")

    default_block = app_source[
        app_source.index("if engine_mode == MODE_EVALUATED:"):
        app_source.index("else:", app_source.index("if engine_mode == MODE_EVALUATED:"))
    ]
    assert "cluster_assignments=" not in default_block
    assert "learner_profiles=" not in default_block
    assert "index=0" in app_source


def test_app_exposes_client_brief_hybrid_with_caveats():
    app_source = (ROOT / "app" / "app.py").read_text(encoding="utf-8")

    assert "MODE_HYBRID" in app_source
    assert "cluster_assignments=clusters" in app_source
    assert "rating_weight=0.5" in app_source
    assert "use_content_similarity=True" in app_source
    assert "build_learning_path(" in app_source
    assert "segment_comparison.csv" in app_source
    assert "08_elbow_and_silhouette.png" in app_source
    assert "recommender_strategy_comparison.csv" in app_source
    assert "clustering_encoding_impact.csv" in app_source
    assert "Full-dataset" in app_source and "descriptive only" in app_source


def test_app_displays_descriptive_and_validation_caveats():
    app_source = (ROOT / "app" / "app.py").read_text(encoding="utf-8")

    assert "Descriptive segment" in app_source
    assert "PCA is a two-dimensional descriptive view" in app_source
    assert "It does not validate live outcome lift" in app_source
    assert "not a validated prerequisite or mastery sequence" in app_source


def test_app_escapes_course_card_html_and_orders_page_config():
    app_source = (ROOT / "app" / "app.py").read_text(encoding="utf-8")

    assert app_source.index("st.set_page_config(") < app_source.index(
        "users, courses, transactions, clusters = load_data()"
    )
    assert 'page_icon="EP"' not in app_source
    assert "html.escape(str(row.CourseName))" in app_source
    assert "html.escape(str(row.CourseCategory))" in app_source
    assert 'html.escape(str(course_row["CourseLevel"]))' in app_source
    assert 'html.escape(str(course_row["CourseType"]))' in app_source
    assert "html.escape(str(getattr(row, \"reason_text\", \"\")))" in app_source
    assert "html.escape(str(getattr(row, \"metadata_warning\", \"\")))" in app_source
    assert "{row.CourseName}" not in app_source
    assert "{row.CourseCategory}" not in app_source
    assert "recommender_hit_difference.csv" in app_source
    assert "recommender_temporal_splits.csv" in app_source
    assert 'pd.isna(learner["Gender"])' in app_source
    assert "use_container_width" not in app_source
    assert 'width="stretch"' in app_source
    assert "compute_repeat_learner_pca" in app_source
    assert "prepare_repeat_learner_matrix" in app_source
    assert "parse_transaction_dates" in app_source
    assert "metric_cols[idx % 2]" in app_source
    assert "Required project datasets are unavailable or incomplete." in app_source
    assert "pd.errors.EmptyDataError" in app_source
    assert 'pd.isna(learner_cluster_matches.iloc[0]["cluster"])' in app_source
    assert "StandardScaler" not in app_source


def test_app_theme_contrast_and_sidebar_metrics():
    config_text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    app_source = (ROOT / "app" / "app.py").read_text(encoding="utf-8")

    assert "[theme]" in config_text
    assert 'base = "light"' in config_text
    assert '[data-testid="stMetricLabel"]' in app_source
    assert '[data-testid="stMetricValue"]' in app_source
    assert "color: #1c2822;" in app_source
    assert '[data-testid="stCaptionContainer"]' not in app_source
    assert 'st.container(key="learner_profile_metrics")' in app_source
    assert ".st-key-learner_profile_metrics" in app_source
    assert '[data-testid="stExpander"] [data-testid="stMetric"]' in app_source
    assert "white-space: normal;" in app_source
    assert "st.columns([1.2, 2.8]" in app_source
