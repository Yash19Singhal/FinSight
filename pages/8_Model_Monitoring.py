"""Module 9: Lightweight Model Monitoring & Data Drift Diagnostics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import DatasetValidationError, load_csv_file
from src.monitoring import compute_drift_report, compute_monitoring_summary
from src.prediction import predict_bulk_transactions
from src.storage import clear_prediction_logs, load_model_runs, load_prediction_logs
from src.ui_components import render_kpi_card, render_page_header
from src.visualizations import plot_drift_comparison, plot_risk_distribution

render_page_header(
    "Model Monitoring & Drift Diagnostics",
    "Track logged prediction volume, risk distribution shifts, input drift indicators (PSI/KS), and ground-truth metrics when labels arrive.",
)

st.info(
    "Governance Note: Data drift warnings (PSI / KS shift) detect changes in incoming transaction distributions—they "
    "do **not** automatically mean model accuracy has degraded. Ground-truth performance is calculated only when verified "
    "fraud labels are available. FinSight does **not** automatically retrain models in production.",
    icon="🛡️",
)

bundles = st.session_state.get("trained_bundles", {})
active_name = st.session_state.get("active_model_name")
active_bundle = bundles.get(active_name) if active_name else None
low_th = float(st.session_state.get("low_threshold", 0.20))
high_th = float(st.session_state.get("high_threshold", 0.70))

logs_df = load_prediction_logs(limit=2000)
summary = compute_monitoring_summary(logs_df, decision_threshold=0.50)

# Section 1: Live Prediction Volume & Risk Mix
st.subheader("Logged Prediction Telemetry (SQLite Store)")
col_reset_l, col_reset_r = st.columns([4, 1])
with col_reset_r:
    if st.button("Clear Prediction Logs", width="stretch"):
        clear_prediction_logs()
        st.success("Cleared prediction logs.")
        st.rerun()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Logged Predictions", f"{summary['total_predictions']:,}", "Single + Bulk scored", tone="blue")
with k2:
    render_kpi_card("High-Risk Logged", f"{summary['risk_counts']['HIGH']:,}", f"Medium: {summary['risk_counts']['MEDIUM']:,}", tone="high")
with k3:
    render_kpi_card("Mean Fraud Score", f"{summary['mean_probability'] * 100:.2f}%", f"Low risk: {summary['risk_counts']['LOW']:,}", tone="neutral")
with k4:
    render_kpi_card("Logged Flagged Exposure", f"${summary['total_flagged_exposure']:,.2f}", "Med + High risk", tone="medium")

if not logs_df.empty:
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.plotly_chart(
            plot_risk_distribution(
                logs_df["fraud_probability"].to_numpy(),
                low_threshold=low_th,
                high_threshold=high_th,
                title="Logged Prediction Score Distribution",
            ),
            width="stretch",
        )
    with c_m2:
        st.markdown("#### Recent Scored Predictions")
        show_cols = [c for c in ["created_at", "source", "model_name", "tx_type", "amount", "fraud_probability", "risk_level", "recommended_action"] if c in logs_df.columns]
        st.dataframe(logs_df[show_cols].head(25), width="stretch", hide_index=True)
else:
    st.info("No live predictions logged yet. Score transactions on **Transaction Prediction** or **Bulk Analysis** to populate telemetry.")

st.divider()

# Section 2: Data Drift & Ground Truth Evaluation
st.subheader("Input Feature Drift Indicators vs. Reference Baseline")

if active_bundle is None:
    st.warning("Train a model first to establish a reference baseline.")
    st.stop()

ref_df = active_bundle.test_metadata_df.copy()

drift_source = st.radio(
    "Compare reference distribution against:",
    options=[
        "Logged Predictions (if >= 10 records)",
        "Upload New / Labeled Monitoring CSV",
        "Held-Out Evaluation Split (Baseline Verification)",
    ],
    horizontal=True,
)

current_df: pd.DataFrame | None = None
labeled_eval_metrics = None

if drift_source.startswith("Upload New"):
    mon_file = st.file_uploader("Upload recent transaction batch (optionally includes ground-truth target column)", type=["csv"], key="mon_upload")
    if mon_file is not None:
        try:
            current_df = load_csv_file(mon_file)
            scored_mon = predict_bulk_transactions(active_bundle, current_df, low_th, high_th)
            target_col = active_bundle.target_col
            if target_col in current_df.columns and current_df[target_col].dropna().nunique() == 2:
                from src.evaluation import evaluate_predictions
                from src.preprocessing import normalize_binary_target

                y_true_mon = normalize_binary_target(current_df[target_col])
                labeled_eval_metrics = evaluate_predictions(
                    y_true=y_true_mon,
                    y_prob=scored_mon["fraud_probability"].to_numpy(),
                    amounts=current_df["amount"] if "amount" in current_df.columns else None,
                )
        except DatasetValidationError as exc:
            st.error(f"Invalid monitoring CSV: {exc}")
elif drift_source.startswith("Logged Predictions"):
    if not logs_df.empty and len(logs_df) >= 10:
        current_df = logs_df.rename(
            columns={
                "oldbalance_org": "oldbalanceOrg",
                "oldbalance_dest": "oldbalanceDest",
                "tx_type": "type",
            }
        )
    else:
        st.info("Need at least 10 logged predictions to run statistical drift tests on live logs; showing baseline comparison below.")
        current_df = ref_df.sample(min(len(ref_df), 500), random_state=7)
else:
    current_df = ref_df.copy()

if current_df is not None and not current_df.empty:
    drift_df = compute_drift_report(ref_df, current_df)
    if not drift_df.empty:
        st.dataframe(drift_df, width="stretch", hide_index=True)
        drift_feature = st.selectbox("Inspect Distribution Comparison", options=drift_df["Feature"].tolist())
        ref_vals = pd.to_numeric(ref_df[drift_feature], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[drift_feature], errors="coerce").dropna().to_numpy()
        st.plotly_chart(plot_drift_comparison(ref_vals, cur_vals, drift_feature), width="stretch")
    else:
        st.info("No overlapping numeric columns found for PSI/KS drift analysis.")

# Section 3: Ground Truth Performance (Distinct from Drift Warnings)
st.subheader("Ground-Truth Model Performance (Verified Labels Only)")
if labeled_eval_metrics is not None:
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        render_kpi_card("Monitoring PR-AUC", f"{labeled_eval_metrics['pr_auc']:.4f}", "Verified ground truth", tone="blue")
    with g2:
        render_kpi_card("Monitoring Precision", f"{labeled_eval_metrics['precision']:.1%}", f"FP: {labeled_eval_metrics['fp']}", tone="low")
    with g3:
        render_kpi_card("Monitoring Recall", f"{labeled_eval_metrics['recall']:.1%}", f"FN: {labeled_eval_metrics['fn']}", tone="low")
    with g4:
        render_kpi_card("Monitoring F1", f"{labeled_eval_metrics['f1_score']:.4f}", f"ROC-AUC: {labeled_eval_metrics['roc_auc']:.4f}", tone="neutral")
else:
    st.caption(
        f"Latest held-out evaluation benchmark for `{active_name}`: "
        f"PR-AUC `{active_bundle.metrics['pr_auc']:.4f}`, Precision `{active_bundle.metrics['precision']:.1%}`, "
        f"Recall `{active_bundle.metrics['recall']:.1%}`. Upload a labeled monitoring CSV above to compute live post-deployment performance."
    )

with st.expander("Model Training History (SQLite Audit Log)"):
    runs_df = load_model_runs(limit=30)
    if not runs_df.empty:
        st.dataframe(runs_df, width="stretch", hide_index=True)
    else:
        st.info("No model runs recorded yet.")
