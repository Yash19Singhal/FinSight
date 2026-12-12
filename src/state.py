"""Session state initialization and cached baseline data/model bootstrapping."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_HIGH_THRESHOLD, DEFAULT_LOW_THRESHOLD
from src.data_loader import (
    generate_demo_paysim_data,
    suggest_excluded_columns,
    suggest_target_column,
)
from src.model_training import get_available_model_names, train_models
from src.storage import init_db, log_model_run


@st.cache_data(show_spinner=False)
def get_cached_demo_dataset(n_rows: int = 12000, seed: int = 42):
    """Generate and cache the deterministic synthetic PaySim demo dataset."""
    return generate_demo_paysim_data(n_rows=n_rows, seed=seed)


@st.cache_resource(show_spinner=False)
def get_cached_demo_models(n_rows: int = 12000, seed: int = 42):
    """Train and cache initial baseline models on the synthetic PaySim demo dataset."""
    df = get_cached_demo_dataset(n_rows=n_rows, seed=seed)
    target_col = "isFraud"
    excluded = suggest_excluded_columns(df, target_col)
    bundles, comparison_df, split = train_models(
        df=df,
        target_col=target_col,
        excluded_cols=excluded,
        model_names=get_available_model_names(),
        test_size=0.20,
        prefer_chronological=True,
        apply_feature_engineering=True,
        use_smote=False,
        decision_threshold=0.50,
        review_cost_per_fp=15.0,
        is_synthetic_demo=True,
        dataset_label="Synthetic PaySim Demo Dataset (12k rows)",
        random_state=seed,
    )
    return df, target_col, excluded, bundles, comparison_df


def initialize_session_state() -> None:
    """Populate session state cleanly on first visit without redundant retraining."""
    init_db()

    if "low_threshold" not in st.session_state:
        st.session_state["low_threshold"] = DEFAULT_LOW_THRESHOLD
    if "high_threshold" not in st.session_state:
        st.session_state["high_threshold"] = DEFAULT_HIGH_THRESHOLD
    if "review_cost_per_fp" not in st.session_state:
        st.session_state["review_cost_per_fp"] = 15.0

    if "dataset_df" not in st.session_state:
        with st.spinner("Initializing FinSight synthetic PaySim demo workspace and baseline models..."):
            df, target_col, excluded, bundles, comparison_df = get_cached_demo_models()

        st.session_state["dataset_df"] = df
        st.session_state["dataset_label"] = "Synthetic PaySim Demo Dataset (12k rows)"
        st.session_state["is_synthetic_demo"] = True
        st.session_state["target_col"] = target_col or suggest_target_column(df)
        st.session_state["excluded_cols"] = excluded
        st.session_state["trained_bundles"] = bundles
        st.session_state["comparison_df"] = comparison_df
        st.session_state["active_model_name"] = str(comparison_df.iloc[0]["Model"])
        st.session_state["baseline_logged"] = True

        # Log baseline run once
        top_bundle = bundles[st.session_state["active_model_name"]]
        log_model_run(
            model_name=top_bundle.model_name,
            dataset_label=top_bundle.dataset_label,
            is_synthetic_demo=True,
            metrics=top_bundle.metrics,
        )

    if "recent_prediction_result" not in st.session_state:
        st.session_state["recent_prediction_result"] = None
    if "bulk_results_df" not in st.session_state:
        st.session_state["bulk_results_df"] = None
