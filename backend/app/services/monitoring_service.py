"""Monitoring service: prediction telemetry, comprehensive drift detection, and ground-truth evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.core.config import MAX_UPLOAD_BYTES
from backend.app.db.models import TransactionPrediction
from backend.app.services.prediction_service import _predict_scores_from_matrix, _prepare_workbench_matrix
from backend.app.services.registry_service import load_model_artifact
from src.dataset_intelligence import check_schema_compatibility, load_tabular_file
from src.evaluation import evaluate_predictions
from src.monitoring import compute_comprehensive_drift
from src.preprocessing import normalize_binary_target


def get_monitoring_dashboard(
    db: Session,
    workspace_id: str = "ws_default",
    model_id: str | None = None,
) -> dict[str, Any]:
    """Compute live prediction telemetry and feature/prediction drift against reference baseline."""
    rows = (
        db.query(TransactionPrediction)
        .filter(TransactionPrediction.workspace_id == workspace_id)
        .order_by(desc(TransactionPrediction.created_at))
        .limit(1000)
        .all()
    )

    total_count = len(rows)
    if total_count > 0:
        avg_score = round(float(np.mean([r.fraud_probability for r in rows])), 4)
        avg_latency = round(float(np.mean([r.latency_ms for r in rows])), 2)
        high_risk = sum(1 for r in rows if r.risk_level == "HIGH")
        med_risk = sum(1 for r in rows if r.risk_level == "MEDIUM")
        low_risk = sum(1 for r in rows if r.risk_level == "LOW")
        action_counts: dict[str, int] = {}
        version_counts: dict[str, int] = {}
        for r in rows:
            action_counts[r.recommended_action] = action_counts.get(r.recommended_action, 0) + 1
            version_counts[r.model_version] = version_counts.get(r.model_version, 0) + 1
    else:
        avg_score = 0.0
        avg_latency = 0.0
        high_risk = med_risk = low_risk = 0
        action_counts = {}
        version_counts = {}

    # Ground-truth performance ONLY if labeled rows exist
    labeled = [r for r in rows if r.actual_label is not None]
    ground_truth_perf: dict[str, Any] | None = None
    if len(labeled) >= 6 and len({r.actual_label for r in labeled}) == 2:
        gt_eval = evaluate_predictions(
            y_true=np.array([int(r.actual_label) for r in labeled]),
            y_prob=np.array([float(r.fraud_probability) for r in labeled]),
            amounts=np.array([float(r.amount) for r in labeled]),
        )
        ground_truth_perf = {
            "labeled_count": len(labeled),
            "precision": round(gt_eval["precision"], 4),
            "recall": round(gt_eval["recall"], 4),
            "f1_score": round(gt_eval["f1_score"], 4),
            "pr_auc": round(gt_eval["pr_auc"], 4),
            "roc_auc": round(gt_eval["roc_auc"], 4),
        }

    # Drift against reference test metadata
    drift_report: dict[str, Any] = {
        "overall_data_drift_status": "Stable",
        "numeric_drift": [],
        "categorical_drift": [],
        "missing_value_drift": [],
        "prediction_drift": None,
    }
    active_mv = None
    try:
        active_mv, artifact = load_model_artifact(db, model_id=model_id, workspace_id=workspace_id)
        ref_df = artifact.test_metadata_df[artifact.raw_input_columns].copy()
        payload_rows = [r.input_payload for r in rows if r.input_payload]
        if len(payload_rows) >= 10:
            cur_df = pd.DataFrame(payload_rows)
            cur_probs = np.array([float(r.fraud_probability) for r in rows if r.input_payload])
            drift_report = compute_comprehensive_drift(
                reference_df=ref_df,
                current_df=cur_df,
                ref_probs=artifact.y_test_score,
                cur_probs=cur_probs,
            )
        else:
            # Self-baseline comparison when <10 live payloads exist
            drift_report = compute_comprehensive_drift(
                reference_df=ref_df,
                current_df=ref_df.head(min(200, len(ref_df))),
                ref_probs=artifact.y_test_score,
                cur_probs=artifact.y_test_score[: min(200, len(artifact.y_test_score))],
            )
    except ValueError:
        pass

    return {
        "prediction_count": total_count,
        "average_risk_score": avg_score,
        "average_latency_ms": avg_latency,
        "high_risk_count": high_risk,
        "risk_distribution": {"LOW": low_risk, "MEDIUM": med_risk, "HIGH": high_risk},
        "decision_distribution": [{"decision": k, "count": v} for k, v in action_counts.items()],
        "model_version_usage": [{"version": k, "count": v} for k, v in version_counts.items()],
        "active_model_version": active_mv.version if active_mv else None,
        "drift": drift_report,
        "ground_truth_performance": ground_truth_perf,
        "auto_retrain_policy": "Disabled — FinSight requires explicit analyst review and confirmation before retraining.",
    }


def evaluate_monitoring_upload(
    db: Session,
    workspace_id: str,
    model_id: str | None,
    filename: str,
    raw_bytes: bytes,
) -> dict[str, Any]:
    """Compare an uploaded monitoring CSV/XLSX/Parquet batch against reference distribution & optional ground truth."""
    mv, artifact = load_model_artifact(db, model_id=model_id, workspace_id=workspace_id)
    cur_df, _ = load_tabular_file(raw_bytes, filename=filename, max_bytes=MAX_UPLOAD_BYTES)

    compat = check_schema_compatibility(cur_df, artifact.raw_input_columns)
    if not compat["is_compatible"]:
        raise ValueError(compat["message"])

    X_sel = _prepare_workbench_matrix(artifact, cur_df)
    cur_probs = _predict_scores_from_matrix(artifact, X_sel)

    ref_df = artifact.test_metadata_df[artifact.raw_input_columns].copy()
    drift = compute_comprehensive_drift(
        reference_df=ref_df,
        current_df=cur_df[artifact.raw_input_columns],
        ref_probs=artifact.y_test_score,
        cur_probs=cur_probs,
    )

    gt_metrics: dict[str, Any] | None = None
    target_col = artifact.target_col
    if target_col and target_col in cur_df.columns and cur_df[target_col].dropna().nunique() == 2:
        y_true = normalize_binary_target(cur_df.dropna(subset=[target_col])[target_col]).to_numpy()
        valid_mask = cur_df[target_col].notna().to_numpy()
        amounts = (
            pd.to_numeric(cur_df.loc[valid_mask, "amount"], errors="coerce").fillna(0.0).to_numpy()
            if "amount" in cur_df.columns
            else None
        )
        gt = evaluate_predictions(y_true=y_true, y_prob=cur_probs[valid_mask], amounts=amounts)
        gt_metrics = {
            "labeled_rows": int(valid_mask.sum()),
            "precision": round(gt["precision"], 4),
            "recall": round(gt["recall"], 4),
            "f1_score": round(gt["f1_score"], 4),
            "pr_auc": round(gt["pr_auc"], 4),
            "roc_auc": round(gt["roc_auc"], 4),
        }

    return {
        "model_version": mv.version,
        "rows_analyzed": len(cur_df),
        "drift": drift,
        "ground_truth_performance": gt_metrics,
    }
