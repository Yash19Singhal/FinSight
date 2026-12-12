"""FinSight — Intelligent Transaction Risk & Fraud Detection Engine."""

from __future__ import annotations

import streamlit as st

from src.config import APP_TAGLINE, APP_TITLE
from src.state import initialize_session_state
from src.ui_components import inject_fintech_css, render_sidebar_status

st.set_page_config(
    page_title=f"{APP_TITLE} — {APP_TAGLINE}",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_fintech_css()
initialize_session_state()

pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/monitoring:", default=True),
    st.Page("pages/2_Data_Management.py", title="Data Management", icon=":material/database:"),
    st.Page("pages/3_Exploratory_Analysis.py", title="Exploratory Analysis", icon=":material/analytics:"),
    st.Page("pages/4_Model_Training.py", title="Model Training", icon=":material/model_training:"),
    st.Page("pages/5_Transaction_Prediction.py", title="Transaction Prediction", icon=":material/shield:"),
    st.Page("pages/6_Bulk_Analysis.py", title="Bulk Analysis", icon=":material/table_view:"),
    st.Page("pages/7_Explainability.py", title="Explainability", icon=":material/psychology:"),
    st.Page("pages/8_Model_Monitoring.py", title="Model Monitoring", icon=":material/query_stats:"),
]

render_sidebar_status()

nav = st.navigation(pages)
nav.run()
