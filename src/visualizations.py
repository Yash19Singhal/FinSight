"""Plotly visualizations styled for FinSight's dark navy fintech interface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import THEME


def apply_fintech_layout(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    """Apply consistent dark navy SaaS styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=THEME["text_primary"]), x=0.01),
        paper_bgcolor="rgba(17, 28, 51, 0.0)",
        plot_bgcolor="rgba(17, 28, 51, 0.65)",
        font=dict(color=THEME["text_primary"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=40, r=24, t=48, b=40),
        legend=dict(
            bgcolor="rgba(10, 17, 32, 0.55)",
            bordercolor=THEME["border"],
            borderwidth=1,
            font=dict(size=11, color=THEME["text_primary"]),
        ),
        xaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
        yaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
    )
    return fig


def plot_transaction_volume_over_time(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Plot legitimate vs fraudulent transaction counts across time steps."""
    working = df.copy()
    if "step" in working.columns and pd.api.types.is_numeric_dtype(working["step"]):
        working["_time_bucket"] = (working["step"] // 12) * 12
        x_label = "Time Step (12-Hour Buckets)"
    else:
        working["_time_bucket"] = np.arange(len(working)) // max(1, len(working) // 30)
        x_label = "Transaction Sequence Bucket"

    grouped = (
        working.groupby(["_time_bucket", target_col], observed=False)
        .size()
        .reset_index(name="Count")
    )
    legit = grouped[grouped[target_col] == 0]
    fraud = grouped[grouped[target_col] == 1]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=legit["_time_bucket"],
            y=legit["Count"],
            mode="lines",
            name="Legitimate",
            line=dict(color=THEME["accent_cyan"], width=2),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fraud["_time_bucket"],
            y=fraud["Count"],
            mode="lines+markers",
            name="Fraudulent",
            yaxis="y2",
            line=dict(color=THEME["risk_high"], width=2),
            marker=dict(size=5),
        )
    )
    apply_fintech_layout(fig, "Transaction & Fraud Volume Over Time", height=350)
    fig.update_layout(
        xaxis_title=x_label,
        yaxis=dict(title="Legitimate Count", gridcolor=THEME["border"]),
        yaxis2=dict(
            title="Fraud Count",
            overlaying="y",
            side="right",
            showgrid=False,
            tickfont=dict(color=THEME["risk_high"]),
        ),
    )
    return fig


def plot_fraud_distribution(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Plot class balance between legitimate and fraudulent transactions."""
    counts = df[target_col].value_counts().sort_index()
    labels = ["Legitimate (0)" if k == 0 else "Fraudulent (1)" for k in counts.index]
    colors = [THEME["risk_low"] if k == 0 else THEME["risk_high"] for k in counts.index]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=counts.values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color=THEME["bg_primary"], width=2)),
                textinfo="label+percent",
                textfont=dict(color=THEME["text_primary"]),
            )
        ]
    )
    return apply_fintech_layout(fig, "Fraud vs. Legitimate Distribution", height=350)


def plot_fraud_by_type(df: pd.DataFrame, target_col: str, type_col: str = "type") -> go.Figure:
    """Plot transaction count and fraud rate by transaction type."""
    summary = (
        df.groupby(type_col, observed=False)[target_col]
        .agg(Total="count", Fraud="sum")
        .reset_index()
    )
    summary["FraudRatePct"] = (summary["Fraud"] / summary["Total"].clip(lower=1) * 100).round(2)
    summary = summary.sort_values("Fraud", ascending=False)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=summary[type_col],
            y=summary["Total"],
            name="Total Transactions",
            marker_color=THEME["accent_blue"],
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Bar(
            x=summary[type_col],
            y=summary["Fraud"],
            name="Fraud Transactions",
            marker_color=THEME["risk_high"],
        )
    )
    fig.add_trace(
        go.Scatter(
            x=summary[type_col],
            y=summary["FraudRatePct"],
            name="Fraud Rate (%)",
            yaxis="y2",
            mode="lines+markers+text",
            text=[f"{v:.2f}%" for v in summary["FraudRatePct"]],
            textposition="top center",
            line=dict(color=THEME["risk_medium"], width=2.5),
            marker=dict(size=7),
        )
    )
    apply_fintech_layout(fig, "Volume & Fraud Rate by Transaction Type", height=360)
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Transaction Count", gridcolor=THEME["border"]),
        yaxis2=dict(
            title="Fraud Rate (%)",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
    )
    return fig


def plot_risk_distribution(
    probabilities: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    title: str = "Predicted Fraud Risk Distribution",
) -> go.Figure:
    """Plot histogram of predicted fraud probabilities colored by decision zones."""
    probs_pct = np.asarray(probabilities, dtype=float) * 100.0
    low_pct = low_threshold * 100.0
    high_pct = high_threshold * 100.0

    low_vals = probs_pct[probs_pct < low_pct]
    med_vals = probs_pct[(probs_pct >= low_pct) & (probs_pct < high_pct)]
    high_vals = probs_pct[probs_pct >= high_pct]

    fig = go.Figure()
    for vals, name, color in [
        (low_vals, f"Low Risk (<{low_pct:.0f}%)", THEME["risk_low"]),
        (med_vals, f"Medium Risk ({low_pct:.0f}-{high_pct:.0f}%)", THEME["risk_medium"]),
        (high_vals, f"High Risk (>={high_pct:.0f}%)", THEME["risk_high"]),
    ]:
        if len(vals) > 0:
            fig.add_trace(
                go.Histogram(
                    x=vals,
                    name=name,
                    marker_color=color,
                    xbins=dict(start=0, end=100, size=5),
                    opacity=0.88,
                )
            )

    fig.add_vline(x=low_pct, line_dash="dash", line_color=THEME["risk_low"], annotation_text="Approve Cutoff")
    fig.add_vline(x=high_pct, line_dash="dash", line_color=THEME["risk_high"], annotation_text="Decline Cutoff")
    apply_fintech_layout(fig, title, height=350)
    fig.update_layout(barmode="stack", xaxis_title="Fraud Probability (%)", yaxis_title="Transactions")
    return fig


def plot_amount_distribution(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Plot log10 transaction amount distribution across legitimate vs fraudulent cases."""
    working = df[["amount", target_col]].dropna().copy()
    working["log10_amount"] = np.log10(working["amount"].clip(lower=1.0))
    working["Class"] = np.where(working[target_col] == 1, "Fraudulent", "Legitimate")

    fig = px.histogram(
        working,
        x="log10_amount",
        color="Class",
        barmode="overlay",
        histnorm="probability density",
        nbins=40,
        color_discrete_map={"Legitimate": THEME["accent_cyan"], "Fraudulent": THEME["risk_high"]},
        opacity=0.65,
    )
    apply_fintech_layout(fig, "Transaction Amount Distribution (Log10 Scale)", height=360)
    fig.update_layout(xaxis_title="log10(Transaction Amount $)", yaxis_title="Density")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Plot Pearson correlation heatmap across numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        fig = go.Figure()
        return apply_fintech_layout(fig, "Insufficient numeric columns for correlation heatmap")

    corr = num_df.corr().round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=corr.values,
            texttemplate="%{text}",
            textfont={"size": 10},
        )
    )
    return apply_fintech_layout(fig, "Numeric Feature Correlation Heatmap", height=420)


def plot_missing_values(df: pd.DataFrame) -> go.Figure:
    """Plot missing value percentages by column."""
    missing = (df.isna().mean() * 100).round(2).reset_index()
    missing.columns = ["Column", "MissingPct"]
    missing = missing.sort_values("MissingPct", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=missing["MissingPct"],
            y=missing["Column"],
            orientation="h",
            marker_color=np.where(missing["MissingPct"] > 0, THEME["risk_medium"], THEME["risk_low"]),
            text=[f"{v:.2f}%" for v in missing["MissingPct"]],
            textposition="outside",
        )
    )
    apply_fintech_layout(fig, "Missing Value Analysis (% per Column)", height=350)
    fig.update_layout(xaxis_title="Missing (%)", xaxis_range=[0, max(5.0, float(missing["MissingPct"].max()) * 1.2)])
    return fig


def plot_pr_curve(metrics: dict, model_name: str) -> go.Figure:
    """Plot Precision-Recall curve emphasizing PR-AUC for imbalanced fraud detection."""
    pr = metrics["pr_curve"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pr["recall"],
            y=pr["precision"],
            mode="lines",
            name=f"{model_name} (PR-AUC = {metrics['pr_auc']:.3f})",
            line=dict(color=THEME["accent_cyan"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.14)",
        )
    )
    apply_fintech_layout(fig, f"Precision-Recall Curve ({model_name})", height=340)
    fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1], yaxis_range=[0, 1.05])
    return fig


def plot_roc_curve(metrics: dict, model_name: str) -> go.Figure:
    """Plot ROC curve with diagonal baseline."""
    roc = metrics["roc_curve"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roc["fpr"],
            y=roc["tpr"],
            mode="lines",
            name=f"{model_name} (ROC-AUC = {metrics['roc_auc']:.3f})",
            line=dict(color=THEME["accent_blue"], width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=THEME["text_muted"], dash="dash", width=1.5),
        )
    )
    apply_fintech_layout(fig, f"ROC Curve ({model_name})", height=340)
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return fig


def plot_confusion_matrix(cm: np.ndarray, model_name: str) -> go.Figure:
    """Plot labeled 2x2 confusion matrix."""
    labels = ["Legitimate (0)", "Fraud (1)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Pred: {l}" for l in labels],
            y=[f"Actual: {l}" for l in labels],
            colorscale=[[0, "#0F172A"], [1, "#2563EB"]],
            text=cm,
            texttemplate="%{text:,}",
            textfont={"size": 15, "color": "#FFFFFF"},
            showscale=False,
        )
    )
    return apply_fintech_layout(fig, f"Confusion Matrix ({model_name})", height=330)


def plot_global_importance(importance_df: pd.DataFrame, title: str, top_n: int = 12) -> go.Figure:
    """Plot horizontal bar chart of top global feature importances."""
    top_df = importance_df.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top_df["Importance"],
            y=top_df["Feature"],
            orientation="h",
            marker_color=THEME["accent_blue"],
            text=[f"{v:.4f}" for v in top_df["Importance"]],
            textposition="outside",
        )
    )
    apply_fintech_layout(fig, title, height=max(320, 28 * len(top_df) + 80))
    fig.update_layout(xaxis_title="Mean Impact Magnitude")
    return fig


def plot_local_contributions(contrib_df: pd.DataFrame, title: str) -> go.Figure:
    """Plot diverging horizontal bar chart for individual transaction risk drivers."""
    ordered = contrib_df.iloc[::-1]
    colors = [THEME["risk_high"] if c >= 0 else THEME["risk_low"] for c in ordered["Contribution"]]
    fig = go.Figure(
        go.Bar(
            x=ordered["Contribution"],
            y=ordered["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{c:+.4f}" for c in ordered["Contribution"]],
            textposition="outside",
        )
    )
    fig.add_vline(x=0.0, line_color=THEME["text_muted"], line_width=1)
    apply_fintech_layout(fig, title, height=max(300, 30 * len(ordered) + 80))
    fig.update_layout(xaxis_title="Contribution (+ Increases Fraud Risk / - Reduces Fraud Risk)")
    return fig


def plot_drift_comparison(ref_vals: np.ndarray, cur_vals: np.ndarray, feature_name: str) -> go.Figure:
    """Plot normalized distribution shift between reference baseline and monitored traffic."""
    fig = go.Figure()
    ref_plot = np.log1p(np.maximum(0, ref_vals)) if "amount" in feature_name.lower() or "balance" in feature_name.lower() else ref_vals
    cur_plot = np.log1p(np.maximum(0, cur_vals)) if "amount" in feature_name.lower() or "balance" in feature_name.lower() else cur_vals
    label_suffix = " (log1p scale)" if ref_plot is not ref_vals else ""

    fig.add_trace(
        go.Histogram(
            x=ref_plot,
            name="Reference Baseline",
            histnorm="probability density",
            marker_color=THEME["accent_cyan"],
            opacity=0.55,
            nbinsx=30,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=cur_plot,
            name="Current Monitored Traffic",
            histnorm="probability density",
            marker_color=THEME["risk_medium"],
            opacity=0.55,
            nbinsx=30,
        )
    )
    apply_fintech_layout(fig, f"Feature Distribution Shift: {feature_name}{label_suffix}", height=340)
    fig.update_layout(barmode="overlay", xaxis_title=feature_name, yaxis_title="Density")
    return fig
