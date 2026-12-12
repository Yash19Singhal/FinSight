"""Module 4: Machine Learning Engine — Training, Imbalance Handling & Evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import validate_dataset
from src.model_training import (
    SMOTE_AVAILABLE,
    get_available_model_names,
    train_models,
)
from src.storage import log_model_run
from src.ui_components import render_kpi_card, render_page_header
from src.visualizations import (
    plot_confusion_matrix,
    plot_pr_curve,
    plot_roc_curve,
)

render_page_header(
    "Model Training & Evaluation",
    "Train leakage-free fraud classifiers, compare PR-AUC and business cost, and select the active inference model.",
)

df: pd.DataFrame | None = st.session_state.get("dataset_df")
target_col: str | None = st.session_state.get("target_col")
excluded_cols: list[str] = st.session_state.get("excluded_cols", [])

if df is None or df.empty or not target_col:
    st.warning("Please load and validate a dataset in **Data Management** first.")
    st.stop()

is_valid, errs, _ = validate_dataset(df, target_col, excluded_cols)
if not is_valid:
    for e in errs:
        st.error(e)
    st.stop()

available_models = get_available_model_names()

with st.expander("Training & Preprocessing Configuration", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        selected_models = st.multiselect(
            "Classification Models",
            options=available_models,
            default=available_models,
            help="Compare linear (Logistic Regression) and non-linear ensemble (Random Forest / XGBoost) classifiers.",
        )
        test_size = st.slider("Held-out Test Split Ratio", min_value=0.10, max_value=0.40, value=0.20, step=0.05)

    with c2:
        prefer_chrono = st.checkbox(
            "Chronological Train/Test Split (by step)",
            value=True,
            help="Trains on earlier time steps and evaluates on later time steps to mirror production deployment.",
        )
        apply_fe = st.checkbox(
            "Enable Decision-Time Feature Engineering",
            value=True,
            help="Computes log_amount, amount-to-balance ratios, drain flags, and time features strictly from pre-transaction inputs.",
        )

    with c3:
        use_smote = st.checkbox(
            "Apply SMOTE Oversampling (Training Set Only)",
            value=False,
            disabled=not SMOTE_AVAILABLE,
            help="Default uses class weighting. Enabling SMOTE oversamples only the training split—never the held-out test set.",
        )
        eval_cutoff = st.slider(
            "Evaluation Classification Cutoff",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Probability cutoff used for Precision/Recall/Confusion Matrix evaluation (separate from PR-AUC/ROC-AUC).",
        )
        fp_cost = st.number_input(
            "Manual Review / False Positive Friction Cost ($)",
            min_value=0.0,
            max_value=500.0,
            value=float(st.session_state.get("review_cost_per_fp", 15.0)),
            step=5.0,
            help="Used to compare false positive operational costs against missed fraud losses.",
        )

    st.caption(
        f"**Leakage Guard:** Excluded `{len(excluded_cols)}` columns: "
        f"`{', '.join(excluded_cols) if excluded_cols else 'None'}`."
    )

    if st.button("Train & Evaluate Selected Models", type="primary"):
        if not selected_models:
            st.error("Select at least one classification model.")
        else:
            with st.spinner("Fitting preprocessing pipeline and training fraud detection models..."):
                bundles, comp_df, _ = train_models(
                    df=df,
                    target_col=target_col,
                    excluded_cols=excluded_cols,
                    model_names=selected_models,
                    test_size=float(test_size),
                    prefer_chronological=prefer_chrono,
                    apply_feature_engineering=apply_fe,
                    use_smote=use_smote,
                    decision_threshold=float(eval_cutoff),
                    review_cost_per_fp=float(fp_cost),
                    is_synthetic_demo=st.session_state.get("is_synthetic_demo", True),
                    dataset_label=st.session_state.get("dataset_label", "Active Dataset"),
                )
                st.session_state["trained_bundles"] = bundles
                st.session_state["comparison_df"] = comp_df
                st.session_state["review_cost_per_fp"] = float(fp_cost)
                best_model = str(comp_df.iloc[0]["Model"])
                st.session_state["active_model_name"] = best_model
                log_model_run(
                    model_name=best_model,
                    dataset_label=bundles[best_model].dataset_label,
                    is_synthetic_demo=bundles[best_model].is_synthetic_demo,
                    metrics=bundles[best_model].metrics,
                )
            st.success(f"Training complete! Top PR-AUC model `{best_model}` is now active.")

bundles = st.session_state.get("trained_bundles", {})
comparison_df = st.session_state.get("comparison_df")

if not bundles or comparison_df is None or comparison_df.empty:
    st.info("Click **Train & Evaluate Selected Models** above to run model training.")
    st.stop()

st.subheader("Model Comparison (Ranked by PR-AUC)")
st.caption(
    "Because fraud datasets are heavily imbalanced, **PR-AUC** (Precision-Recall Area Under Curve) and "
    "**Estimated Business Cost** are prioritized over raw accuracy."
)
st.dataframe(comparison_df, width="stretch", hide_index=True)

# Active Model Selector
model_options = list(bundles.keys())
current_active = st.session_state.get("active_model_name")
default_idx = model_options.index(current_active) if current_active in model_options else 0

selected_active = st.selectbox(
    "Select Active Model for Prediction, Bulk Scoring & Explainability",
    options=model_options,
    index=default_idx,
)
if selected_active != current_active:
    st.session_state["active_model_name"] = selected_active
    st.success(f"Active inference model switched to `{selected_active}`.")

bundle = bundles[selected_active]
m = bundle.metrics

st.caption(
    f"**Split Strategy:** {bundle.split_strategy} | "
    f"**Train:** {bundle.train_size:,} rows ({bundle.train_fraud_count:,} fraud) | "
    f"**Held-out Test:** {bundle.test_size:,} rows ({bundle.test_fraud_count:,} fraud) | "
    f"**Imbalance Handling:** {'SMOTE (train only)' if bundle.use_smote else 'Class Weighting'}"
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("PR-AUC", f"{m['pr_auc']:.4f}", "Primary ranking metric", tone="blue")
with k2:
    render_kpi_card("Precision", f"{m['precision']:.1%}", f"FP: {m['fp']:,}", tone="low")
with k3:
    render_kpi_card("Recall", f"{m['recall']:.1%}", f"FN: {m['fn']:,}", tone="low" if m["recall"] >= 0.7 else "medium")
with k4:
    render_kpi_card("F1-Score", f"{m['f1_score']:.4f}", f"ROC-AUC: {m['roc_auc']:.4f}", tone="neutral")
with k5:
    render_kpi_card(
        "Est. Business Cost",
        f"${m['total_estimated_cost']:,.0f}",
        f"Prevented: ${m['prevented_fraud_amount']:,.0f}",
        tone="medium",
    )

st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

c_pr, c_roc, c_cm = st.columns(3)
with c_pr:
    st.plotly_chart(plot_pr_curve(m, selected_active), width="stretch")
with c_roc:
    st.plotly_chart(plot_roc_curve(m, selected_active), width="stretch")
with c_cm:
    st.plotly_chart(plot_confusion_matrix(m["confusion_matrix"], selected_active), width="stretch")

with st.expander("Detailed Classification Report & Cost Breakdown"):
    st.code(m["classification_report_text"], language="text")
    st.markdown(
        f"- **Missed Fraud Loss (False Negatives):** `${m['missed_fraud_amount']:,.2f}` ({m['fn']} transactions)\n"
        f"- **False Positive Review Cost:** `${m['fp_operational_cost']:,.2f}` ({m['fp']} transactions)\n"
        f"- **Prevented Fraud Value (True Positives):** `${m['prevented_fraud_amount']:,.2f}` ({m['tp']} transactions)"
    )
