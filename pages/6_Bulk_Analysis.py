"""Module 8: Bulk Transaction Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import DatasetValidationError, dataframe_to_csv_bytes, load_csv_file
from src.prediction import predict_bulk_transactions
from src.storage import log_predictions
from src.ui_components import render_kpi_card, render_page_header
from src.visualizations import plot_risk_distribution

render_page_header(
    "Bulk Transaction Analysis",
    "Score CSV transaction batches in bulk, filter flagged risk tiers, inspect total financial exposure, and export scored results.",
)

bundles = st.session_state.get("trained_bundles", {})
active_name = st.session_state.get("active_model_name")

if not bundles or not active_name or active_name not in bundles:
    st.warning("Train or initialize a model in **Model Training** first.")
    st.stop()

bundle = bundles[active_name]
low_th = float(st.session_state.get("low_threshold", 0.20))
high_th = float(st.session_state.get("high_threshold", 0.70))

c_up, c_demo = st.columns([1.5, 1.0])
with c_up:
    bulk_file = st.file_uploader(
        "Upload CSV batch for bulk fraud scoring",
        type=["csv"],
        help="Upload a CSV containing transaction attributes (missing or unseen categorical values are handled safely).",
    )
with c_demo:
    st.markdown("#### Quick Batch Test")
    st.caption("Score the held-out evaluation split or download a clean sample CSV template.")
    b1, b2 = st.columns(2)
    with b1:
        run_eval_batch = st.button("Score Held-Out Batch", type="primary", width="stretch")
    with b2:
        sample_template = bundle.test_metadata_df[bundle.raw_input_columns].head(250)
        st.download_button(
            "Sample CSV",
            data=dataframe_to_csv_bytes(sample_template),
            file_name="finsight_sample_batch.csv",
            mime="text/csv",
            width="stretch",
        )

batch_df: pd.DataFrame | None = None
batch_source_label = ""

if bulk_file is not None:
    try:
        batch_df = load_csv_file(bulk_file)
        batch_source_label = bulk_file.name
    except DatasetValidationError as exc:
        st.error(f"Invalid bulk CSV: {exc}")
elif run_eval_batch:
    batch_df = bundle.test_metadata_df[bundle.raw_input_columns].head(1000).copy()
    batch_source_label = "Held-Out Evaluation Batch (1,000 rows)"

if batch_df is not None:
    with st.spinner(f"Scoring {len(batch_df):,} transactions with {active_name}..."):
        scored_df = predict_bulk_transactions(
            bundle=bundle,
            df=batch_df,
            low_threshold=low_th,
            high_threshold=high_th,
        )
        st.session_state["bulk_results_df"] = scored_df
        st.session_state["bulk_source_label"] = batch_source_label

        # Log up to 300 rows from batch to monitoring DB to keep SQLite lightweight
        sample_log = scored_df.head(300)
        records = [
            {
                "source": "bulk",
                "model_name": active_name,
                "tx_type": row.get("type", "CUSTOM"),
                "amount": float(row.get("amount", 0.0)) if pd.notna(row.get("amount", 0.0)) else 0.0,
                "oldbalance_org": float(row.get("oldbalanceOrg", 0.0)) if pd.notna(row.get("oldbalanceOrg", 0.0)) else 0.0,
                "oldbalance_dest": float(row.get("oldbalanceDest", 0.0)) if pd.notna(row.get("oldbalanceDest", 0.0)) else 0.0,
                "fraud_probability": float(row["fraud_probability"]),
                "risk_level": str(row["risk_level"]),
                "recommended_action": str(row["recommended_action"]),
                "estimated_exposure": float(row["estimated_exposure"]),
            }
            for _, row in sample_log.iterrows()
        ]
        log_predictions(records)
    st.success(f"Scored {len(scored_df):,} transactions from `{batch_source_label}`.")

scored_df: pd.DataFrame | None = st.session_state.get("bulk_results_df")
if scored_df is None or scored_df.empty:
    st.info("Upload a transaction CSV or click **Score Held-Out Batch** to run bulk risk analysis.")
    st.stop()

# Summary KPIs
total_rows = len(scored_df)
high_df = scored_df[scored_df["risk_level"] == "HIGH"]
med_df = scored_df[scored_df["risk_level"] == "MEDIUM"]
flagged_df = scored_df[scored_df["risk_level"].isin(["MEDIUM", "HIGH"])]

flagged_amount = float(pd.to_numeric(flagged_df.get("amount", 0.0), errors="coerce").fillna(0.0).sum())
total_exposure = float(flagged_df["estimated_exposure"].sum())

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Total Scored", f"{total_rows:,}", st.session_state.get("bulk_source_label", ""), tone="blue")
with k2:
    render_kpi_card("High-Risk Transactions", f"{len(high_df):,}", f"Medium risk: {len(med_df):,}", tone="high")
with k3:
    render_kpi_card("Flagged Gross Volume", f"${flagged_amount:,.2f}", "Medium + High risk amounts", tone="medium")
with k4:
    render_kpi_card("Total Risk Exposure", f"${total_exposure:,.2f}", "Probability-weighted exposure", tone="high")

st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

c_chart, c_dl = st.columns([2, 1])
with c_chart:
    st.plotly_chart(
        plot_risk_distribution(scored_df["fraud_probability"].to_numpy(), low_th, high_th, "Bulk Batch Risk Distribution"),
        width="stretch",
    )
with c_dl:
    st.markdown("#### Export Scored Results")
    st.download_button(
        "Download Full Scored CSV",
        data=dataframe_to_csv_bytes(scored_df),
        file_name="finsight_bulk_predictions.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )
    risk_breakdown = scored_df["risk_level"].value_counts().rename_axis("Risk Level").reset_index(name="Count")
    st.dataframe(risk_breakdown, width="stretch", hide_index=True)

# Risk Filter & High-Risk Table
st.subheader("Scored Transaction Explorer")
selected_risks = st.multiselect(
    "Filter by Risk Category",
    options=["HIGH", "MEDIUM", "LOW"],
    default=["HIGH", "MEDIUM"],
)
filtered = scored_df[scored_df["risk_level"].isin(selected_risks)].sort_values("fraud_probability", ascending=False)
st.caption(f"Showing {len(filtered):,} matching transactions (sorted by highest fraud probability).")
st.dataframe(filtered.head(250), width="stretch", hide_index=True)
