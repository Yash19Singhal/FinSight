"""Shared dark navy fintech UI components, CSS styling, badges, and KPI cards."""

from __future__ import annotations

import html

import streamlit as st

from src.config import (
    ACTION_APPROVE,
    ACTION_DECLINE,
    APP_TAGLINE,
    APP_TITLE,
    DEMO_DISCLOSURE,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    THEME,
)


def inject_fintech_css() -> None:
    """Inject consistent dark navy fintech SaaS styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME["bg_primary"]};
            color: {THEME["text_primary"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #080E1A;
            border-right: 1px solid {THEME["border"]};
        }}
        .fs-header {{
            padding: 0.75rem 1.1rem;
            background: linear-gradient(135deg, {THEME["bg_card"]} 0%, {THEME["bg_elevated"]} 100%);
            border: 1px solid {THEME["border"]};
            border-radius: 10px;
            margin-bottom: 1rem;
        }}
        .fs-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {THEME["text_primary"]};
            margin: 0;
            letter-spacing: -0.02em;
        }}
        .fs-subtitle {{
            font-size: 0.90rem;
            color: {THEME["text_muted"]};
            margin-top: 0.2rem;
        }}
        .fs-kpi-card {{
            background-color: {THEME["bg_card"]};
            border: 1px solid {THEME["border"]};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            height: 100%;
        }}
        .fs-kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {THEME["text_muted"]};
            margin-bottom: 0.35rem;
        }}
        .fs-kpi-value {{
            font-size: 1.48rem;
            font-weight: 700;
            color: {THEME["text_primary"]};
            line-height: 1.2;
        }}
        .fs-kpi-sub {{
            font-size: 0.78rem;
            color: {THEME["text_muted"]};
            margin-top: 0.3rem;
        }}
        .fs-badge {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }}
        .fs-badge-low {{
            background-color: rgba(16, 185, 129, 0.16);
            color: {THEME["risk_low"]};
            border: 1px solid rgba(16, 185, 129, 0.45);
        }}
        .fs-badge-medium {{
            background-color: rgba(245, 158, 11, 0.16);
            color: {THEME["risk_medium"]};
            border: 1px solid rgba(245, 158, 11, 0.45);
        }}
        .fs-badge-high {{
            background-color: rgba(239, 68, 68, 0.16);
            color: {THEME["risk_high"]};
            border: 1px solid rgba(239, 68, 68, 0.45);
        }}
        .fs-badge-info {{
            background-color: rgba(37, 99, 235, 0.18);
            color: {THEME["accent_cyan"]};
            border: 1px solid rgba(56, 189, 248, 0.40);
        }}
        .fs-decision-panel {{
            background-color: {THEME["bg_card"]};
            border: 1px solid {THEME["border"]};
            border-left-width: 4px;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-top: 0.5rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(page_title: str, description: str) -> None:
    """Render standardized page header with active dataset/model context."""
    active_model = st.session_state.get("active_model_name", "No Model Trained")
    dataset_label = st.session_state.get("dataset_label", "No Dataset Loaded")
    is_demo = st.session_state.get("is_synthetic_demo", True)

    st.markdown(
        f"""
        <div class="fs-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <div class="fs-title">{html.escape(page_title)}</div>
                    <div class="fs-subtitle">{html.escape(description)}</div>
                </div>
                <div style="display:flex; gap:0.45rem; flex-wrap:wrap;">
                    <span class="fs-badge fs-badge-info">Dataset: {html.escape(str(dataset_label))}</span>
                    <span class="fs-badge fs-badge-info">Model: {html.escape(str(active_model))}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_demo:
        st.info(DEMO_DISCLOSURE, icon="ℹ️")


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    tone: str = "neutral",
) -> None:
    """Render a clean KPI metric card."""
    accent_map = {
        "neutral": THEME["text_primary"],
        "low": THEME["risk_low"],
        "medium": THEME["risk_medium"],
        "high": THEME["risk_high"],
        "blue": THEME["accent_cyan"],
    }
    val_color = accent_map.get(tone, THEME["text_primary"])
    sub_html = f'<div class="fs-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="fs-kpi-card">
            <div class="fs-kpi-label">{html.escape(label)}</div>
            <div class="fs-kpi-value" style="color:{val_color};">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_level: str) -> str:
    """Return HTML pill badge for LOW/MEDIUM/HIGH risk level."""
    cls = {
        RISK_LOW: "fs-badge-low",
        RISK_MEDIUM: "fs-badge-medium",
        RISK_HIGH: "fs-badge-high",
    }.get(risk_level, "fs-badge-info")
    return f'<span class="fs-badge {cls}">{html.escape(risk_level)} RISK</span>'


def action_badge_html(action: str) -> str:
    """Return HTML pill badge for APPROVE / MANUAL REVIEW / DECLINE."""
    cls = {
        ACTION_APPROVE: "fs-badge-low",
        ACTION_DECLINE: "fs-badge-high",
    }.get(action, "fs-badge-medium")
    return f'<span class="fs-badge {cls}">{html.escape(action)}</span>'


def render_sidebar_status() -> None:
    """Render FinSight branding and active risk engine configuration in sidebar."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 0.8rem 0; border-bottom: 1px solid {THEME["border"]}; margin-bottom: 0.8rem;">
                <div style="font-size: 1.35rem; font-weight: 800; color: {THEME["text_primary"]}; letter-spacing:-0.02em;">
                    🛡️ {APP_TITLE}
                </div>
                <div style="font-size: 0.78rem; color: {THEME["text_muted"]}; margin-top: 0.15rem;">
                    {APP_TAGLINE}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        df = st.session_state.get("dataset_df")
        active_model = st.session_state.get("active_model_name")
        bundles = st.session_state.get("trained_bundles", {})
        low_th = st.session_state.get("low_threshold", 0.20)
        high_th = st.session_state.get("high_threshold", 0.70)

        st.markdown("**Engine Status**")
        if df is not None:
            st.caption(f"Rows loaded: `{len(df):,}`")
        if active_model and active_model in bundles:
            m = bundles[active_model].metrics
            st.caption(f"Active model: `{active_model}`")
            st.caption(f"Held-out PR-AUC: `{m['pr_auc']:.3f}` | Recall: `{m['recall']:.1%}`")
        else:
            st.caption("Active model: `None trained`")

        st.markdown("**Decision Policy**")
        st.caption(f"Approve: `< {low_th * 100:.0f}%`")
        st.caption(f"Manual Review: `{low_th * 100:.0f}% – {high_th * 100:.0f}%`")
        st.caption(f"Decline: `>= {high_th * 100:.0f}%`")
