"""Module 5 & 6: Single Transaction Risk Prediction & Business Decision Engine."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import PAYSIM_TRANSACTION_TYPES, THEME
from src.decision_engine import THRESHOLD_CALIBRATION_NOTE, apply_decision_thresholds
from src.explainability import explain_single_prediction
from src.prediction import predict_single_transaction
from src.storage import log_predictions
from src.ui_components import (
    action_badge_html,
    render_kpi_card,
    render_page_header,
    risk_badge_html,
)
from src.visualizations import plot_local_contributions

render_page_header(
    "Transaction Risk Prediction & Decision Engine",
    "Score individual transactions using real-time ML inference, apply configurable risk thresholds, and inspect contributing risk drivers.",
)

bundles = st.session_state.get("trained_bundles", {})
active_name = st.session_state.get("active_model_name")

if not bundles or not active_name or active_name not in bundles:
    st.warning("No trained model is active. Train a model in **Model Training** first.")
    st.stop()

bundle = bundles[active_name]
df_ref: pd.DataFrame | None = st.session_state.get("dataset_df")

# Decision Policy Threshold Controls
with st.expander("Business Decision Engine Thresholds", expanded=False):
    st.caption(THRESHOLD_CALIBRATION_NOTE)
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        low_th = st.slider(
            "Low Risk / Approve Cutoff (below this = APPROVE)",
            min_value=0.05,
            max_value=0.50,
            value=float(st.session_state.get("low_threshold", 0.20)),
            step=0.05,
        )
    with t_col2:
        high_th = st.slider(
            "High Risk / Decline Cutoff (at or above this = DECLINE)",
            min_value=max(low_th + 0.05, 0.30),
            max_value=0.95,
            value=max(float(st.session_state.get("high_threshold", 0.70)), low_th + 0.05),
            step=0.05,
        )
    st.session_state["low_threshold"] = low_th
    st.session_state["high_threshold"] = high_th

low_th = float(st.session_state.get("low_threshold", 0.20))
high_th = float(st.session_state.get("high_threshold", 0.70))

# Determine whether active model expects standard PaySim fields or custom schema
raw_cols = bundle.raw_input_columns
is_paysim_inputs = {"type", "amount", "oldbalanceOrg", "oldbalanceDest"}.issubset(set(raw_cols))

if is_paysim_inputs:
    st.markdown("#### Quick Input Scenarios (Populates Form Only — Scored Live by Active Model)")
    p1, p2, _ = st.columns([1, 1, 2])
    with p1:
        if st.button("Load Typical Payment Scenario", width="stretch"):
            st.session_state["tx_form_type"] = "PAYMENT"
            st.session_state["tx_form_amount"] = 1850.0
            st.session_state["tx_form_orig"] = 42500.0
            st.session_state["tx_form_dest"] = 0.0
            st.session_state["tx_form_step"] = 180
    with p2:
        if st.button("Load High-Value Drain Transfer", width="stretch"):
            st.session_state["tx_form_type"] = "TRANSFER"
            st.session_state["tx_form_amount"] = 345000.0
            st.session_state["tx_form_orig"] = 345000.0
            st.session_state["tx_form_dest"] = 0.0
            st.session_state["tx_form_step"] = 510

with st.form("single_tx_form"):
    st.markdown("#### Transaction Details")
    tx_payload: dict[str, Any] = {}

    if is_paysim_inputs:
        c1, c2, c3 = st.columns(3)
        with c1:
            type_opts = PAYSIM_TRANSACTION_TYPES
            default_type = st.session_state.get("tx_form_type", "TRANSFER")
            tx_payload["type"] = st.selectbox(
                "Transaction Type",
                options=type_opts,
                index=type_opts.index(default_type) if default_type in type_opts else 0,
            )
            tx_payload["amount"] = st.number_input(
                "Transaction Amount ($)",
                min_value=0.0,
                max_value=50_000_000.0,
                value=float(st.session_state.get("tx_form_amount", 125000.0)),
                step=500.0,
            )
        with c2:
            tx_payload["oldbalanceOrg"] = st.number_input(
                "Origin Account Balance ($)",
                min_value=0.0,
                max_value=100_000_000.0,
                value=float(st.session_state.get("tx_form_orig", 130000.0)),
                step=500.0,
                help="Account balance BEFORE transaction execution.",
            )
            tx_payload["oldbalanceDest"] = st.number_input(
                "Destination Account Balance ($)",
                min_value=0.0,
                max_value=100_000_000.0,
                value=float(st.session_state.get("tx_form_dest", 0.0)),
                step=500.0,
                help="Recipient balance BEFORE transaction execution.",
            )
        with c3:
            if "step" in raw_cols:
                tx_payload["step"] = st.number_input(
                    "Simulation Time Step (Hour 1–744)",
                    min_value=1,
                    max_value=2000,
                    value=int(st.session_state.get("tx_form_step", 320)),
                    step=1,
                )
        # Fill any extra custom columns if dataset had additional columns
        for col in raw_cols:
            if col not in tx_payload:
                if col in bundle.numeric_columns:
                    med = float(df_ref[col].median()) if df_ref is not None and col in df_ref.columns else 0.0
                    tx_payload[col] = st.number_input(col, value=med)
                else:
                    tx_payload[col] = st.text_input(col, value="UNKNOWN")
    else:
        # Generic dynamic form for any custom uploaded CSV schema
        cols_grid = st.columns(3)
        for idx, col in enumerate(raw_cols):
            with cols_grid[idx % 3]:
                if col in bundle.numeric_columns:
                    med = float(df_ref[col].median()) if df_ref is not None and col in df_ref.columns and pd.notna(df_ref[col].median()) else 0.0
                    tx_payload[col] = st.number_input(col, value=med)
                else:
                    opts = (
                        df_ref[col].dropna().astype(str).unique().tolist()[:30]
                        if df_ref is not None and col in df_ref.columns
                        else ["DEFAULT"]
                    )
                    tx_payload[col] = st.selectbox(col, options=opts or ["DEFAULT"])

    submitted = st.form_submit_button("Assess Transaction Risk", type="primary")

if submitted:
    with st.spinner("Running trained model inference & generating explanation..."):
        pred = predict_single_transaction(bundle, tx_payload)
        expl = explain_single_prediction(bundle, pred["transformed_row"], top_k=8)
        amt_val = float(tx_payload.get("amount", 0.0))
        decision = apply_decision_thresholds(
            fraud_probability=pred["fraud_probability"],
            transaction_amount=amt_val,
            low_threshold=low_th,
            high_threshold=high_th,
            contributing_factors=expl["human_reasons"],
        )

        result_pack = {
            "tx_payload": tx_payload,
            "model_name": active_name,
            "prediction": pred,
            "explanation": expl,
            "decision": decision,
        }
        st.session_state["recent_prediction_result"] = result_pack

        log_predictions(
            [
                {
                    "source": "single",
                    "model_name": active_name,
                    "tx_type": tx_payload.get("type", "CUSTOM"),
                    "amount": amt_val,
                    "oldbalance_org": float(tx_payload.get("oldbalanceOrg", 0.0)),
                    "oldbalance_dest": float(tx_payload.get("oldbalanceDest", 0.0)),
                    "fraud_probability": pred["fraud_probability"],
                    "risk_level": decision["risk_level"],
                    "recommended_action": decision["recommended_action"],
                    "estimated_exposure": decision["estimated_exposure"],
                }
            ]
        )

result_pack = st.session_state.get("recent_prediction_result")
if result_pack is not None:
    dec = result_pack["decision"]
    expl = result_pack["explanation"]
    prob_pct = dec["fraud_probability_pct"]
    risk_lvl = dec["risk_level"]
    action = dec["recommended_action"]

    tone = "low" if risk_lvl == "LOW" else ("medium" if risk_lvl == "MEDIUM" else "high")
    border_col = THEME["risk_low"] if risk_lvl == "LOW" else (THEME["risk_medium"] if risk_lvl == "MEDIUM" else THEME["risk_high"])

    st.subheader("Risk Assessment Result")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card("Fraud Probability", f"{prob_pct:.1f}%", f"Model: {result_pack['model_name']}", tone=tone)
    with r2:
        render_kpi_card("Risk Category", risk_lvl, f"Thresholds: <{low_th*100:.0f}% / >={high_th*100:.0f}%", tone=tone)
    with r3:
        render_kpi_card("Recommended Action", action, "Business Decision Engine", tone=tone)
    with r4:
        render_kpi_card("Estimated Exposure", f"${dec['estimated_exposure']:,.2f}", "Probability × Amount", tone=tone)

    st.markdown(
        f"""
        <div class="fs-decision-panel" style="border-left-color:{border_col};">
            <div style="display:flex; gap:0.6rem; align-items:center; margin-bottom:0.5rem;">
                {risk_badge_html(risk_lvl)}
                {action_badge_html(action)}
            </div>
            <div style="color:{THEME['text_primary']}; font-size:0.95rem; line-height:1.5;">
                {dec['explanation']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    col_reasons, col_chart = st.columns([1.0, 1.35])
    with col_reasons:
        st.markdown(f"**Key Contributing Risk Factors** ({expl['method_label']})")
        for reason in expl["human_reasons"]:
            st.markdown(f"- {reason}")
        st.caption(THRESHOLD_CALIBRATION_NOTE)
    with col_chart:
        st.plotly_chart(
            plot_local_contributions(expl["top_contributions_df"], "Local Risk Factor Contributions"),
            width="stretch",
        )
else:
    st.info("Enter transaction parameters above and click **Assess Transaction Risk** to run real-time model inference.")
