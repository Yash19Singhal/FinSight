"""Lightweight model monitoring, feature drift diagnostics, and labeled performance tracking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.evaluation import evaluate_predictions


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current numeric distributions."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 10 or len(act) < 5:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.maximum(exp_counts / max(1, len(exp)), 1e-4)
    act_pct = np.maximum(act_counts / max(1, len(act)), 1e-4)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)


def classify_drift_status(psi_value: float, ks_pvalue: float) -> str:
    """Categorize drift indicator strictly as a data shift warning (not model accuracy)."""
    if psi_value >= 0.25 or (ks_pvalue < 0.01 and psi_value >= 0.15):
        return "Significant Drift"
    if psi_value >= 0.10 or ks_pvalue < 0.05:
        return "Moderate Shift"
    return "Stable"


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compare numeric feature distributions between reference baseline and incoming traffic."""
    if reference_df is None or reference_df.empty or current_df is None or current_df.empty:
        return pd.DataFrame()

    if numeric_cols is None:
        candidate_cols = ["amount", "oldbalanceOrg", "oldbalanceDest", "step"]
        numeric_cols = [c for c in candidate_cols if c in reference_df.columns and c in current_df.columns]

    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) < 5 or len(cur_vals) < 5:
            continue

        psi_val = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        ref_mean = float(np.mean(ref_vals))
        cur_mean = float(np.mean(cur_vals))
        shift_pct = ((cur_mean - ref_mean) / max(1e-6, abs(ref_mean))) * 100.0

        rows.append(
            {
                "Feature": col,
                "Reference Mean": round(ref_mean, 2),
                "Current Mean": round(cur_mean, 2),
                "Mean Shift %": round(shift_pct, 2),
                "PSI": psi_val,
                "KS Statistic": round(float(ks_stat), 4),
                "KS p-value": round(float(ks_p), 4),
                "Drift Warning": classify_drift_status(psi_val, float(ks_p)),
            }
        )

    return pd.DataFrame(rows)


def compute_monitoring_summary(
    logs_df: pd.DataFrame,
    decision_threshold: float = 0.50,
) -> dict[str, Any]:
    """Summarize logged prediction volume, risk breakdown, and labeled ground truth metrics."""
    if logs_df is None or logs_df.empty:
        return {
            "total_predictions": 0,
            "risk_counts": {"LOW": 0, "MEDIUM": 0, "HIGH": 0},
            "mean_probability": 0.0,
            "total_flagged_exposure": 0.0,
            "has_ground_truth": False,
            "ground_truth_metrics": None,
        }

    risk_vc = logs_df["risk_level"].value_counts().to_dict() if "risk_level" in logs_df.columns else {}
    risk_counts = {
        "LOW": int(risk_vc.get("LOW", 0)),
        "MEDIUM": int(risk_vc.get("MEDIUM", 0)),
        "HIGH": int(risk_vc.get("HIGH", 0)),
    }

    mean_prob = float(logs_df["fraud_probability"].mean()) if "fraud_probability" in logs_df.columns else 0.0
    flagged = logs_df[logs_df["risk_level"].isin(["MEDIUM", "HIGH"])] if "risk_level" in logs_df.columns else logs_df
    total_flagged_exposure = float(flagged["estimated_exposure"].sum()) if "estimated_exposure" in flagged.columns else 0.0

    has_gt = False
    gt_metrics = None
    if "actual_label" in logs_df.columns:
        labeled = logs_df.dropna(subset=["actual_label"])
        if len(labeled) >= 10 and labeled["actual_label"].nunique() == 2:
            has_gt = True
            amounts = labeled["amount"] if "amount" in labeled.columns else None
            gt_metrics = evaluate_predictions(
                y_true=labeled["actual_label"].astype(int),
                y_prob=labeled["fraud_probability"].astype(float),
                decision_threshold=decision_threshold,
                amounts=amounts,
            )

    return {
        "total_predictions": int(len(logs_df)),
        "risk_counts": risk_counts,
        "mean_probability": round(mean_prob, 4),
        "total_flagged_exposure": round(total_flagged_exposure, 2),
        "has_ground_truth": has_gt,
        "ground_truth_metrics": gt_metrics,
    }
