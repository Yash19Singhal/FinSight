"""Module 7: Explainable AI (SHAP & Transparent Feature Contributions)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.explainability import compute_global_importance, explain_single_prediction
from src.ui_components import render_page_header
from src.visualizations import plot_global_importance, plot_local_contributions

render_page_header(
    "Explainable AI (Model Transparency)",
    "Inspect global model drivers and per-transaction feature contributions increasing or reducing predicted fraud risk.",
)

bundles = st.session_state.get("trained_bundles", {})
active_name = st.session_state.get("active_model_name")

if not bundles or not active_name or active_name not in bundles:
    st.warning("Train or initialize a model in **Model Training** first.")
    st.stop()

bundle = bundles[active_name]

# Global Feature Importance
st.subheader(f"Global Feature Importance — {active_name}")
with st.spinner("Computing global feature attributions..."):
    global_res = compute_global_importance(bundle, max_samples=200)

if global_res["is_shap"]:
    st.success(f"Method: **{global_res['method_label']}**")
else:
    st.info(
        f"Method: **{global_res['method_label']}**. "
        "SHAP could not run for this configuration, so FinSight displays transparent model-intrinsic importance."
    )

col_g1, col_g2 = st.columns([1.4, 1.0])
with col_g1:
    st.plotly_chart(
        plot_global_importance(global_res["importance_df"], f"Top Global Drivers ({active_name})"),
        width="stretch",
    )
with col_g2:
    st.dataframe(global_res["importance_df"].head(15), width="stretch", hide_index=True)

st.divider()

# Local Transaction Explanation
st.subheader("Individual Transaction Feature Contributions")

recent_pack = st.session_state.get("recent_prediction_result")
source_choices = ["Inspect Held-Out Evaluation Transaction"]
if recent_pack is not None and recent_pack.get("model_name") == active_name:
    source_choices.insert(0, "Latest Single Prediction (from Transaction Prediction page)")

selected_source = st.radio("Select transaction to explain", options=source_choices, horizontal=True)

if selected_source.startswith("Latest Single Prediction") and recent_pack is not None:
    local_expl = recent_pack["explanation"]
    prob = recent_pack["decision"]["fraud_probability"]
    st.caption(f"Predicted Fraud Probability: **{prob * 100:.1f}%** | Method: **{local_expl['method_label']}**")
else:
    eval_probs = np.asarray(bundle.y_test_prob, dtype=float)
    top_indices = np.argsort(-eval_probs)[:40]
    tx_labels = []
    for rank, idx in enumerate(top_indices):
        row_meta = bundle.test_metadata_df.iloc[int(idx)]
        tx_type = row_meta.get("type", "TX")
        amt = float(row_meta.get("amount", 0.0))
        tx_labels.append(f"#{rank + 1} | Row {int(idx)} | {tx_type} ${amt:,.2f} | Prob {eval_probs[idx] * 100:.1f}%")

    chosen_label = st.selectbox("Select a held-out transaction (sorted by predicted risk)", options=tx_labels)
    chosen_pos = tx_labels.index(chosen_label)
    chosen_idx = int(top_indices[chosen_pos])

    transformed_row = bundle.X_test_transformed[chosen_idx]
    local_expl = explain_single_prediction(bundle, transformed_row, top_k=10)
    st.caption(
        f"Predicted Fraud Probability: **{eval_probs[chosen_idx] * 100:.1f}%** | "
        f"Actual Label: **{int(bundle.y_test[chosen_idx])}** | "
        f"Method: **{local_expl['method_label']}**"
    )

st.plotly_chart(
    plot_local_contributions(local_expl["top_contributions_df"], "Feature Contributions for Selected Transaction"),
    width="stretch",
)

c_inc, c_dec = st.columns(2)
with c_inc:
    st.markdown("#### Factors Increasing Predicted Risk")
    inc_df = pd.DataFrame(local_expl["increasing_factors"])
    if not inc_df.empty:
        st.dataframe(inc_df[["Feature", "Contribution"]], width="stretch", hide_index=True)
    else:
        st.info("No features showed positive risk contribution for this transaction.")

with c_dec:
    st.markdown("#### Factors Reducing Predicted Risk")
    dec_df = pd.DataFrame(local_expl["decreasing_factors"])
    if not dec_df.empty:
        st.dataframe(dec_df[["Feature", "Contribution"]], width="stretch", hide_index=True)
    else:
        st.info("No features showed negative risk contribution for this transaction.")
