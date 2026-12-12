"""Module 1: Overview Dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.decision_engine import apply_decision_thresholds
from src.ui_components import render_kpi_card, render_page_header
from src.visualizations import (
    plot_fraud_by_type,
    plot_fraud_distribution,
    plot_risk_distribution,
    plot_transaction_volume_over_time,
)

render_page_header(
    "Overview Dashboard",
    "Real-time fraud risk posture, model performance on held-out evaluation data, and exposure summary.",
)

df: pd.DataFrame | None = st.session_state.get("dataset_df")
target_col: str | None = st.session_state.get("target_col")
bundles: dict = st.session_state.get("trained_bundles", {})
active_name: str | None = st.session_state.get("active_model_name")
low_th: float = st.session_state.get("low_threshold", 0.20)
high_th: float = st.session_state.get("high_threshold", 0.70)

if df is None or df.empty:
    st.warning("No dataset is currently loaded. Go to **Data Management** to load the demo dataset or upload a CSV.")
    st.stop()

if not bundles or not active_name or active_name not in bundles:
    st.warning("No trained model is active. Go to **Model Training** to train fraud detection models.")
    st.stop()

bundle = bundles[active_name]
metrics = bundle.metrics
eval_df = bundle.test_metadata_df.copy()
eval_probs = np.asarray(bundle.y_test_prob, dtype=float)

# Compute dynamic risk decisions on the held-out evaluation split
eval_amounts = (
    pd.to_numeric(eval_df["amount"], errors="coerce").fillna(0.0).to_numpy()
    if "amount" in eval_df.columns
    else np.zeros(len(eval_df))
)

risk_levels = []
actions = []
exposures = []
for p, amt in zip(eval_probs, eval_amounts):
    d = apply_decision_thresholds(float(p), float(amt), low_threshold=low_th, high_threshold=high_th)
    risk_levels.append(d["risk_level"])
    actions.append(d["recommended_action"])
    exposures.append(d["estimated_exposure"])

eval_df["Fraud Probability"] = eval_probs
eval_df["Risk Level"] = risk_levels
eval_df["Recommended Action"] = actions
eval_df["Est. Exposure ($)"] = exposures

total_analyzed = len(df)
high_risk_count = int((eval_probs >= high_th).sum())
high_risk_pct = (high_risk_count / max(1, len(eval_probs))) * 100.0
dataset_fraud_rate = (float(df[target_col].mean()) * 100.0) if target_col in df.columns else 0.0
total_tx_value = float(pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).sum()) if "amount" in df.columns else 0.0
potential_exposure = float(eval_df.loc[eval_df["Risk Level"].isin(["MEDIUM", "HIGH"]), "Est. Exposure ($)"].sum())

# Row 1 KPIs: Transaction & Exposure Metrics
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        "Transactions Analyzed",
        f"{total_analyzed:,}",
        f"Held-out eval set: {len(eval_df):,} rows",
        tone="blue",
    )
with c2:
    render_kpi_card(
        "High-Risk Flagged (Eval)",
        f"{high_risk_count:,}",
        f"{high_risk_pct:.2f}% at >= {high_th * 100:.0f}% threshold",
        tone="high",
    )
with c3:
    render_kpi_card(
        "Dataset Fraud Rate",
        f"{dataset_fraud_rate:.2f}%",
        f"Total value: ${total_tx_value:,.0f}",
        tone="medium",
    )
with c4:
    render_kpi_card(
        "Potential Fraud Exposure",
        f"${potential_exposure:,.2f}",
        "Risk-weighted exposure (Med + High eval)",
        tone="high",
    )

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

# Row 2 KPIs: Active Model Evaluation Metrics
m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card(
        "Model PR-AUC",
        f"{metrics['pr_auc']:.4f}",
        f"Primary imbalanced metric ({active_name})",
        tone="blue",
    )
with m2:
    render_kpi_card(
        "Model Precision",
        f"{metrics['precision']:.1%}",
        f"FP count: {metrics['fp']:,} | TP: {metrics['tp']:,}",
        tone="low",
    )
with m3:
    render_kpi_card(
        "Model Recall",
        f"{metrics['recall']:.1%}",
        f"FN missed: {metrics['fn']:,}",
        tone="low" if metrics["recall"] >= 0.7 else "medium",
    )
with m4:
    render_kpi_card(
        "Held-Out ROC-AUC",
        f"{metrics['roc_auc']:.4f}",
        f"Split: {bundle.split_strategy.split('(')[0].strip()}",
        tone="neutral",
    )

st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

# Row 3 Charts
left, right = st.columns([1.45, 1.0])
with left:
    if target_col in df.columns:
        st.plotly_chart(plot_transaction_volume_over_time(df, target_col), width="stretch")
with right:
    if target_col in df.columns:
        st.plotly_chart(plot_fraud_distribution(df, target_col), width="stretch")

# Row 4 Charts
left2, right2 = st.columns(2)
with left2:
    if "type" in df.columns and target_col in df.columns:
        st.plotly_chart(plot_fraud_by_type(df, target_col, "type"), width="stretch")
    else:
        st.info("Transaction type breakdown requires a 'type' column.")
with right2:
    st.plotly_chart(
        plot_risk_distribution(eval_probs, low_threshold=low_th, high_threshold=high_th),
        width="stretch",
    )

# Row 5: Recent / Highest-Risk Suspicious Transactions from Held-Out Evaluation
st.subheader("Top Flagged Suspicious Transactions (Held-Out Evaluation Set)")
display_cols = [
    c
    for c in [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        target_col,
        "Fraud Probability",
        "Risk Level",
        "Recommended Action",
        "Est. Exposure ($)",
    ]
    if c in eval_df.columns
]

suspicious_df = (
    eval_df.sort_values("Fraud Probability", ascending=False)[display_cols]
    .head(15)
    .copy()
)
suspicious_df["Fraud Probability"] = (suspicious_df["Fraud Probability"] * 100).map(lambda x: f"{x:.1f}%")
if "amount" in suspicious_df.columns:
    suspicious_df["amount"] = suspicious_df["amount"].map(lambda x: f"${float(x):,.2f}")
if "Est. Exposure ($)" in suspicious_df.columns:
    suspicious_df["Est. Exposure ($)"] = suspicious_df["Est. Exposure ($)"].map(lambda x: f"${float(x):,.2f}")

st.dataframe(suspicious_df, width="stretch", hide_index=True)
