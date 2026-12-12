"""Module 3: Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import THEME
from src.ui_components import render_page_header
from src.visualizations import (
    apply_fintech_layout,
    plot_amount_distribution,
    plot_correlation_heatmap,
    plot_fraud_by_type,
    plot_fraud_distribution,
    plot_missing_values,
)

render_page_header(
    "Exploratory Data Analysis",
    "Interactive distributions, class imbalance diagnostics, behavioral patterns, and feature correlations.",
)

df: pd.DataFrame | None = st.session_state.get("dataset_df")
target_col: str | None = st.session_state.get("target_col")

if df is None or df.empty or not target_col or target_col not in df.columns:
    st.warning("Load a valid dataset with a binary target column in **Data Management** first.")
    st.stop()

# Ensure numeric target view for EDA aggregations
eda_df = df.copy()
if eda_df[target_col].nunique(dropna=True) == 2 and not pd.api.types.is_numeric_dtype(eda_df[target_col]):
    eda_df[target_col] = pd.factorize(eda_df[target_col])[0]

# Row 1: Fraud vs Legitimate & Amount Distribution
col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(plot_fraud_distribution(eda_df, target_col), width="stretch")
with col2:
    if "amount" in eda_df.columns:
        st.plotly_chart(plot_amount_distribution(eda_df, target_col), width="stretch")
    else:
        st.info("Column `amount` not found in the active dataset.")

# Row 2: Transaction Type Analysis & Missing Values
col3, col4 = st.columns(2)
with col3:
    if "type" in eda_df.columns:
        st.plotly_chart(plot_fraud_by_type(eda_df, target_col, "type"), width="stretch")
    else:
        st.info("Column `type` not found in the active dataset.")
with col4:
    st.plotly_chart(plot_missing_values(eda_df), width="stretch")

# Row 3: Correlation Heatmap & Behavioral Patterns
col5, col6 = st.columns(2)
with col5:
    numeric_subset = [c for c in eda_df.columns if pd.api.types.is_numeric_dtype(eda_df[c])]
    st.plotly_chart(plot_correlation_heatmap(eda_df[numeric_subset[:12]]), width="stretch")

with col6:
    if "step" in eda_df.columns and pd.api.types.is_numeric_dtype(eda_df["step"]):
        hourly = eda_df.copy()
        hourly["Hour of Day"] = (hourly["step"] % 24).astype(int)
        hourly_summary = (
            hourly.groupby("Hour of Day", observed=False)[target_col]
            .agg(Total="count", Fraud="sum")
            .reset_index()
        )
        hourly_summary["Fraud Rate (%)"] = (
            hourly_summary["Fraud"] / hourly_summary["Total"].clip(lower=1) * 100
        ).round(2)
        fig_hour = px.bar(
            hourly_summary,
            x="Hour of Day",
            y="Fraud Rate (%)",
            color="Fraud Rate (%)",
            color_continuous_scale=[[0, THEME["accent_blue"]], [1, THEME["risk_high"]]],
        )
        apply_fintech_layout(fig_hour, "Behavioral Pattern: Fraud Rate by Hour of Day", height=420)
        st.plotly_chart(fig_hour, width="stretch")
    elif "amount" in eda_df.columns and "oldbalanceOrg" in eda_df.columns:
        sample_scatter = eda_df.sample(min(2500, len(eda_df)), random_state=42)
        fig_sc = px.scatter(
            sample_scatter,
            x="oldbalanceOrg",
            y="amount",
            color=sample_scatter[target_col].astype(str),
            color_discrete_map={"0": THEME["accent_cyan"], "1": THEME["risk_high"]},
            opacity=0.65,
        )
        apply_fintech_layout(fig_sc, "Origin Balance vs. Transaction Amount", height=420)
        st.plotly_chart(fig_sc, width="stretch")

# Summary Statistics Table by Fraud Label
if "amount" in eda_df.columns:
    st.subheader("Transaction Amount Summary by Class")
    summary_stats = (
        eda_df.groupby(target_col, observed=False)["amount"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    summary_stats[target_col] = summary_stats[target_col].map(lambda x: "Fraud (1)" if x == 1 else "Legitimate (0)")
    for col in ["mean", "median", "std", "min", "max"]:
        summary_stats[col] = summary_stats[col].map(lambda v: f"${v:,.2f}" if pd.notna(v) else "N/A")
    st.dataframe(summary_stats, width="stretch", hide_index=True)
