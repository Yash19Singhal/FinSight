"""Module 2: Data Management — CSV Upload, Demo Dataset, Inspection & Validation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import LOCAL_PAYSIM_PATH
from src.data_loader import (
    DatasetValidationError,
    generate_demo_paysim_data,
    inspect_dataset,
    load_csv_file,
    load_local_paysim_sample,
    suggest_excluded_columns,
    suggest_target_column,
    validate_dataset,
)
from src.model_training import get_available_model_names, train_models
from src.storage import log_model_run
from src.ui_components import render_kpi_card, render_page_header

render_page_header(
    "Data Management",
    "Load the synthetic PaySim demo dataset or upload custom transaction CSVs, inspect schema health, and configure leakage guards.",
)

source_tab, upload_tab = st.tabs(["Demo & Local Datasets", "Upload Custom CSV"])

with source_tab:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Synthetic PaySim Demo Generator")
        st.caption(
            "Generates deterministic, synthetic PaySim-schema transactions (steps, types, pre-tx balances, fraud labels) "
            "with zero external dependencies."
        )
        demo_rows = st.slider("Demo dataset size (rows)", min_value=2000, max_value=30000, value=12000, step=2000)
        demo_seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42, step=1)
        if st.button("Load Synthetic Demo Dataset", type="primary", width="stretch"):
            with st.spinner("Generating synthetic PaySim demo dataset and retraining baseline models..."):
                new_df = generate_demo_paysim_data(n_rows=int(demo_rows), seed=int(demo_seed))
                target = "isFraud"
                excluded = suggest_excluded_columns(new_df, target)
                bundles, comp_df, _ = train_models(
                    df=new_df,
                    target_col=target,
                    excluded_cols=excluded,
                    model_names=get_available_model_names(),
                    is_synthetic_demo=True,
                    dataset_label=f"Synthetic PaySim Demo ({demo_rows:,} rows)",
                )
                st.session_state["dataset_df"] = new_df
                st.session_state["dataset_label"] = f"Synthetic PaySim Demo ({demo_rows:,} rows)"
                st.session_state["is_synthetic_demo"] = True
                st.session_state["target_col"] = target
                st.session_state["excluded_cols"] = excluded
                st.session_state["trained_bundles"] = bundles
                st.session_state["comparison_df"] = comp_df
                st.session_state["active_model_name"] = str(comp_df.iloc[0]["Model"])
            st.success(f"Loaded {len(new_df):,} synthetic PaySim rows and updated baseline models.")
            st.rerun()

    with col_b:
        st.markdown("#### Local PaySim CSV Sample (Optional)")
        if LOCAL_PAYSIM_PATH.exists():
            st.caption(
                f"Detected local PaySim archive (`{LOCAL_PAYSIM_PATH.name}`). Load a memory-safe chronological sample."
            )
            sample_rows = st.slider("Local PaySim sample size", min_value=5000, max_value=60000, value=25000, step=5000)
            if st.button("Load Local PaySim Sample", width="stretch"):
                with st.spinner("Sampling local PaySim CSV safely..."):
                    local_df = load_local_paysim_sample(LOCAL_PAYSIM_PATH, max_rows=int(sample_rows))
                    target = "isFraud"
                    excluded = suggest_excluded_columns(local_df, target)
                    bundles, comp_df, _ = train_models(
                        df=local_df,
                        target_col=target,
                        excluded_cols=excluded,
                        model_names=get_available_model_names(),
                        is_synthetic_demo=True,
                        dataset_label=f"PaySim Synthetic Sample ({len(local_df):,} rows)",
                    )
                    st.session_state["dataset_df"] = local_df
                    st.session_state["dataset_label"] = f"PaySim Synthetic Sample ({len(local_df):,} rows)"
                    st.session_state["is_synthetic_demo"] = True
                    st.session_state["target_col"] = target
                    st.session_state["excluded_cols"] = excluded
                    st.session_state["trained_bundles"] = bundles
                    st.session_state["comparison_df"] = comp_df
                    st.session_state["active_model_name"] = str(comp_df.iloc[0]["Model"])
                st.success(f"Loaded {len(local_df):,} sampled PaySim rows.")
                st.rerun()
        else:
            st.info(
                "No multi-hundred-MB local PaySim archive found in the working directory (normal for cloud deployment). "
                "Use the Synthetic PaySim Demo Generator or upload your own CSV."
            )

with upload_tab:
    st.markdown("#### Upload Transaction CSV")
    uploaded_file = st.file_uploader(
        "Upload a labeled CSV file for fraud modeling",
        type=["csv"],
        help="Must contain a binary target column (e.g., isFraud) and at least 20 rows.",
    )
    if uploaded_file is not None:
        try:
            uploaded_df = load_csv_file(uploaded_file)
            suggested_target = suggest_target_column(uploaded_df)
            suggested_excluded = suggest_excluded_columns(uploaded_df, suggested_target or "")

            st.success(f"Parsed `{uploaded_file.name}`: {len(uploaded_df):,} rows × {len(uploaded_df.columns)} columns.")
            st.dataframe(uploaded_df.head(10), width="stretch")

            u_target = st.selectbox(
                "Select target column for uploaded dataset",
                options=list(uploaded_df.columns),
                index=list(uploaded_df.columns).index(suggested_target) if suggested_target in uploaded_df.columns else 0,
                key="upload_target_select",
            )
            u_excluded = st.multiselect(
                "Columns to exclude (identifiers / post-transaction leakage fields)",
                options=[c for c in uploaded_df.columns if c != u_target],
                default=[c for c in suggested_excluded if c != u_target],
                key="upload_excluded_select",
            )
            is_valid, errs, warns = validate_dataset(uploaded_df, u_target, u_excluded)
            for w in warns:
                st.warning(w)
            for e in errs:
                st.error(e)

            if is_valid and st.button("Activate Uploaded Dataset", type="primary"):
                st.session_state["dataset_df"] = uploaded_df
                st.session_state["dataset_label"] = f"Uploaded: {uploaded_file.name}"
                st.session_state["is_synthetic_demo"] = False
                st.session_state["target_col"] = u_target
                st.session_state["excluded_cols"] = u_excluded
                with st.spinner("Training models on uploaded dataset..."):
                    bundles, comp_df, _ = train_models(
                        df=uploaded_df,
                        target_col=u_target,
                        excluded_cols=u_excluded,
                        model_names=get_available_model_names(),
                        is_synthetic_demo=False,
                        dataset_label=f"Uploaded: {uploaded_file.name}",
                    )
                    st.session_state["trained_bundles"] = bundles
                    st.session_state["comparison_df"] = comp_df
                    st.session_state["active_model_name"] = str(comp_df.iloc[0]["Model"])
                    top_b = bundles[st.session_state["active_model_name"]]
                    log_model_run(top_b.model_name, top_b.dataset_label, False, top_b.metrics)
                st.success("Uploaded dataset activated and models trained.")
                st.rerun()
        except DatasetValidationError as exc:
            st.error(f"Invalid CSV upload: {exc}")

st.divider()

# Active Dataset Diagnostics
df: pd.DataFrame | None = st.session_state.get("dataset_df")
if df is None:
    st.stop()

current_target = st.session_state.get("target_col") or suggest_target_column(df)
current_excluded = st.session_state.get("excluded_cols", [])

st.subheader("Active Dataset Diagnostics & Leakage Controls")
c_cfg1, c_cfg2 = st.columns([1, 2])
with c_cfg1:
    new_target = st.selectbox(
        "Target Column",
        options=list(df.columns),
        index=list(df.columns).index(current_target) if current_target in df.columns else 0,
        help="Binary column indicating fraud (1) vs legitimate (0).",
    )
with c_cfg2:
    valid_excl_defaults = [c for c in current_excluded if c in df.columns and c != new_target]
    new_excluded = st.multiselect(
        "Excluded Columns (IDs & Post-Transaction Leakage)",
        options=[c for c in df.columns if c != new_target],
        default=valid_excl_defaults,
        help="PaySim identifiers (nameOrig, nameDest) and post-transaction fields (newbalanceOrig, newbalanceDest, isFlaggedFraud) are excluded by default.",
    )

if new_target != current_target or new_excluded != current_excluded:
    st.session_state["target_col"] = new_target
    st.session_state["excluded_cols"] = new_excluded

diag = inspect_dataset(df, new_target)
is_valid, errs, warns = validate_dataset(df, new_target, new_excluded)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Rows", f"{diag['n_rows']:,}", f"Columns: {diag['n_cols']}", tone="blue")
with k2:
    render_kpi_card("Missing Cells", f"{diag['total_missing']:,}", "Imputed safely at train time", tone="neutral" if diag["total_missing"] == 0 else "medium")
with k3:
    render_kpi_card("Duplicate Rows", f"{diag['duplicate_rows']:,}", f"Memory: {diag['memory_mb']} MB", tone="neutral")
with k4:
    imb = f"{diag['imbalance_ratio']}:1" if diag["imbalance_ratio"] else "N/A"
    fr = f"{diag['fraud_rate_pct']:.2f}% positive" if diag["fraud_rate_pct"] is not None else ""
    render_kpi_card("Class Imbalance", imb, fr, tone="medium")

for e in errs:
    st.error(e)
for w in warns:
    st.warning(w)
if is_valid:
    st.success("Dataset passed structural validation and leakage checks.")

t1, t2 = st.tabs(["Schema & Missingness", "Data Preview (First 100 Rows)"])
with t1:
    st.dataframe(diag["schema_summary"], width="stretch", hide_index=True)
with t2:
    st.dataframe(df.head(100), width="stretch", hide_index=True)
