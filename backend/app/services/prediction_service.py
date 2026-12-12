"""Prediction scoring, explainability waterfall, bulk scoring, and cost-sensitive threshold analysis."""

from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.app.core.config import MAX_UPLOAD_BYTES
from backend.app.db.models import ModelVersion, TransactionPrediction
from backend.app.schemas.api import SinglePredictionRequest, ThresholdAnalysisRequest
from backend.app.services.audit_service import record_audit_event
from backend.app.services.registry_service import load_model_artifact
from src.data_loader import dataframe_to_csv_bytes
from src.dataset_intelligence import check_schema_compatibility, load_tabular_file
from src.decision_engine import analyze_threshold_curve, apply_decision_thresholds
from src.explainability import compute_global_importance, explain_single_prediction
from src.feature_engineering import engineer_features
from src.workbench import (
    TASK_ANOMALY,
    TASK_BINARY,
    TASK_MULTICLASS,
    TASK_REGRESSION,
    WorkbenchExperimentResult,
    _expand_datetime_features,
    _transform_with_selector,
)


def _prepare_workbench_matrix(artifact: WorkbenchExperimentResult, df: pd.DataFrame) -> np.ndarray:
    """Transform raw input rows identically to the trained Workbench pipeline."""
    working = df.copy()
    for col in artifact.raw_input_columns:
        if col not in working.columns:
            working[col] = np.nan
    working = working[artifact.raw_input_columns].copy()

    dt_cols = [c for c in artifact.config.datetime_cols if c in working.columns]
    if dt_cols:
        working = _expand_datetime_features(working, dt_cols)
    if artifact.config.apply_feature_engineering:
        working = engineer_features(working)

    for col in artifact.expected_feature_columns:
        if col not in working.columns:
            working[col] = np.nan
    working = working[artifact.expected_feature_columns].copy()

    for c in artifact.numeric_columns:
        if c in working.columns:
            working[c] = pd.to_numeric(working[c], errors="coerce")
    for c in artifact.categorical_columns:
        if c in working.columns:
            working[c] = working[c].where(working[c].isna(), working[c].astype(str))

    X_mat = artifact.preprocessor.transform(working)
    return _transform_with_selector(artifact.feature_selector, X_mat)


def _predict_scores_from_matrix(artifact: WorkbenchExperimentResult, X_sel: np.ndarray) -> np.ndarray:
    """Return probability / continuous prediction / normalized anomaly score array."""
    if artifact.task_type == TASK_BINARY:
        return np.clip(artifact.estimator.predict_proba(X_sel)[:, 1], 0.0, 1.0)
    if artifact.task_type == TASK_MULTICLASS:
        probs = artifact.estimator.predict_proba(X_sel)
        return np.max(probs, axis=1)
    if artifact.task_type == TASK_REGRESSION:
        return np.asarray(artifact.estimator.predict(X_sel), dtype=float)
    # Anomaly detection: normalize negative decision_function into [0, 1] using test range
    raw_df = -artifact.estimator.decision_function(X_sel)
    ref_raw = -artifact.estimator.decision_function(artifact.X_test_transformed)
    lo, hi = float(np.min(ref_raw)), float(np.max(ref_raw))
    return np.clip((raw_df - lo) / max(1e-9, hi - lo), 0.0, 1.0)


def score_single_transaction(
    db: Session,
    req: SinglePredictionRequest,
    persist: bool = True,
) -> dict[str, Any]:
    """Run live ML inference, decision engine evaluation, and local explainability."""
    t0 = time.perf_counter()
    mv, artifact = load_model_artifact(db, model_id=req.model_id, workspace_id=req.workspace_id)

    row_df = pd.DataFrame([req.features])
    X_sel = _prepare_workbench_matrix(artifact, row_df)
    scores = _predict_scores_from_matrix(artifact, X_sel)
    score_val = float(scores[0])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    expl = explain_single_prediction(artifact, X_sel[0], top_k=8)
    amount_val = float(pd.to_numeric(req.features.get("amount", 0.0), errors="coerce") or 0.0)
    tx_type = str(req.features.get("type", req.features.get("channel", "STANDARD")))

    if artifact.task_type in {TASK_BINARY, TASK_ANOMALY}:
        decision = apply_decision_thresholds(
            fraud_probability=score_val,
            transaction_amount=amount_val,
            low_threshold=req.low_threshold,
            high_threshold=req.high_threshold,
            contributing_factors=expl["human_reasons"],
        )
    elif artifact.task_type == TASK_MULTICLASS:
        probs = artifact.estimator.predict_proba(X_sel)[0]
        pred_idx = int(np.argmax(probs))
        pred_label = artifact.class_labels[pred_idx] if pred_idx < len(artifact.class_labels) else str(pred_idx)
        decision = {
            "fraud_probability": score_val,
            "fraud_probability_pct": round(score_val * 100.0, 2),
            "risk_level": "MEDIUM" if score_val < 0.7 else "HIGH",
            "recommended_action": f"CLASS: {pred_label}",
            "estimated_exposure": round(score_val * amount_val, 2),
            "explanation": f"Predicted class '{pred_label}' with {score_val * 100:.1f}% confidence.",
        }
    else:
        decision = {
            "fraud_probability": 0.0,
            "fraud_probability_pct": 0.0,
            "risk_level": "LOW",
            "recommended_action": f"PRED: {score_val:,.2f}",
            "estimated_exposure": round(max(0.0, score_val), 2),
            "explanation": f"Predicted numeric target value: {score_val:,.2f}.",
        }

    tx_ref = req.transaction_ref or f"TX-{uuid.uuid4().hex[:8].upper()}"
    pred_id = f"prd_{uuid.uuid4().hex[:12]}"

    expl_summary = {
        "method_label": expl["method_label"],
        "is_shap": expl["is_shap"],
        "base_value": expl["base_value"],
        "human_reasons": expl["human_reasons"],
        "contributions": expl["top_contributions_df"].to_dict(orient="records"),
    }

    if persist:
        tp = TransactionPrediction(
            id=pred_id,
            workspace_id=req.workspace_id,
            transaction_ref=tx_ref,
            model_id=mv.id,
            model_version=mv.version,
            source="single",
            tx_type=tx_type,
            amount=amount_val,
            fraud_probability=float(decision["fraud_probability"]) if artifact.task_type != TASK_REGRESSION else float(score_val),
            risk_level=decision["risk_level"],
            recommended_action=decision["recommended_action"],
            estimated_exposure=float(decision["estimated_exposure"]),
            latency_ms=latency_ms,
            input_payload={k: (None if pd.isna(v) else v) for k, v in req.features.items()},
            explanation_summary=expl_summary,
        )
        db.add(tp)
        db.commit()

    return {
        "prediction_id": pred_id,
        "transaction_ref": tx_ref,
        "model_id": mv.id,
        "model_version": mv.version,
        "algorithm": mv.algorithm,
        "task_type": artifact.task_type,
        "raw_prediction": round(score_val, 4),
        "latency_ms": latency_ms,
        "decision": decision,
        "explanation": expl_summary,
    }


def score_bulk_upload(
    db: Session,
    workspace_id: str,
    model_id: str | None,
    filename: str,
    raw_bytes: bytes,
    low_threshold: float = 0.20,
    high_threshold: float = 0.70,
) -> dict[str, Any]:
    """Validate schema compatibility and score an uploaded unlabeled transaction batch."""
    t0 = time.perf_counter()
    mv, artifact = load_model_artifact(db, model_id=model_id, workspace_id=workspace_id)
    df, _ = load_tabular_file(raw_bytes, filename=filename, max_bytes=MAX_UPLOAD_BYTES)

    compat = check_schema_compatibility(df, artifact.raw_input_columns)
    if not compat["is_compatible"]:
        raise ValueError(compat["message"])

    X_sel = _prepare_workbench_matrix(artifact, df)
    scores = _predict_scores_from_matrix(artifact, X_sel)
    total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    per_row_latency = round(total_latency_ms / max(1, len(df)), 3)

    scored_df = df.copy()
    scored_df["prediction_score"] = np.round(scores, 4)

    risk_levels: list[str] = []
    actions: list[str] = []
    exposures: list[float] = []
    amounts = (
        pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy()
        if "amount" in df.columns
        else np.zeros(len(df))
    )

    for s, amt in zip(scores, amounts):
        if artifact.task_type in {TASK_BINARY, TASK_ANOMALY}:
            dec = apply_decision_thresholds(float(s), float(amt), low_threshold=low_threshold, high_threshold=high_threshold)
            risk_levels.append(dec["risk_level"])
            actions.append(dec["recommended_action"])
            exposures.append(dec["estimated_exposure"])
        else:
            risk_levels.append("LOW")
            actions.append(f"PRED: {float(s):.2f}")
            exposures.append(round(float(s), 2))

    scored_df["risk_level"] = risk_levels
    scored_df["recommended_action"] = actions
    scored_df["estimated_exposure"] = exposures

    # Persist up to 200 prioritized rows (all high risk + sample) for investigation & monitoring
    priority_df = scored_df.copy()
    priority_df["_orig_idx"] = np.arange(len(priority_df))
    priority_df = priority_df.sort_values("prediction_score", ascending=False).head(200)

    db_rows: list[TransactionPrediction] = []
    for _, row in priority_df.iterrows():
        orig_i = int(row["_orig_idx"])
        raw_payload = {c: (None if pd.isna(row[c]) else row[c]) for c in artifact.raw_input_columns if c in row}
        tx_ref = str(row.get("nameOrig") or row.get("transaction_id") or f"BULK-{orig_i + 1:05d}")
        db_rows.append(
            TransactionPrediction(
                id=f"prd_{uuid.uuid4().hex[:12]}",
                workspace_id=workspace_id,
                transaction_ref=tx_ref,
                model_id=mv.id,
                model_version=mv.version,
                source="bulk",
                tx_type=str(row.get("type", "CUSTOM")),
                amount=float(amounts[orig_i]),
                fraud_probability=float(row["prediction_score"]),
                risk_level=str(row["risk_level"]),
                recommended_action=str(row["recommended_action"]),
                estimated_exposure=float(row["estimated_exposure"]),
                latency_ms=per_row_latency,
                input_payload=raw_payload,
                explanation_summary={},
            )
        )
    db.add_all(db_rows)
    db.commit()

    record_audit_event(
        db=db,
        workspace_id=workspace_id,
        actor="analyst",
        action_type="BULK_SCORING",
        entity_type="model_version",
        entity_id=mv.id,
        details={"filename": filename, "rows_scored": len(scored_df), "high_risk_count": risk_levels.count("HIGH")},
    )

    preview_rows = (
        scored_df.sort_values("prediction_score", ascending=False)
        .head(200)
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    return {
        "model_id": mv.id,
        "model_version": mv.version,
        "algorithm": mv.algorithm,
        "rows_scored": int(len(scored_df)),
        "latency_ms": total_latency_ms,
        "risk_counts": {
            "HIGH": risk_levels.count("HIGH"),
            "MEDIUM": risk_levels.count("MEDIUM"),
            "LOW": risk_levels.count("LOW"),
        },
        "total_exposure": round(float(sum(exposures)), 2),
        "preview_rows": preview_rows,
        "csv_content": dataframe_to_csv_bytes(scored_df).decode("utf-8"),
    }


def run_cost_threshold_analysis(
    db: Session,
    req: ThresholdAnalysisRequest,
    workspace_id: str = "ws_default",
) -> dict[str, Any]:
    """Analyze threshold tradeoffs on the active binary model's held-out evaluation split."""
    mv, artifact = load_model_artifact(db, model_id=req.model_id, workspace_id=workspace_id)
    if artifact.task_type != TASK_BINARY or artifact.y_test is None:
        raise ValueError("Cost-sensitive threshold optimization applies to binary classification models.")

    amounts = (
        pd.to_numeric(artifact.test_metadata_df["amount"], errors="coerce").fillna(req.fn_cost).to_numpy()
        if "amount" in artifact.test_metadata_df.columns
        else None
    )
    analysis = analyze_threshold_curve(
        y_true=artifact.y_test,
        y_prob=artifact.y_test_score,
        amounts=amounts,
        fp_cost=req.fp_cost,
        fn_cost=req.fn_cost,
        investigation_cost=req.investigation_cost,
        low_threshold=req.low_threshold,
        risk_tolerance=req.risk_tolerance,
    )
    analysis["model_id"] = mv.id
    analysis["model_version"] = mv.version
    analysis["algorithm"] = mv.algorithm
    return analysis


def get_model_explainability(
    db: Session,
    workspace_id: str = "ws_default",
    model_id: str | None = None,
    prediction_id: str | None = None,
) -> dict[str, Any]:
    """Return global feature importance (SHAP or labeled fallback) and local transaction waterfall."""
    mv, artifact = load_model_artifact(db, model_id=model_id, workspace_id=workspace_id)
    global_res = compute_global_importance(artifact, max_samples=180)

    local_expl: dict[str, Any]
    inspected_ref = "Top Flagged Evaluation Row"
    inspected_prob = 0.0

    if prediction_id:
        pred_row = db.query(TransactionPrediction).filter(TransactionPrediction.id == prediction_id).first()
        if pred_row and pred_row.input_payload:
            row_df = pd.DataFrame([pred_row.input_payload])
            X_sel = _prepare_workbench_matrix(artifact, row_df)
            local_expl = explain_single_prediction(artifact, X_sel[0], top_k=10)
            inspected_ref = pred_row.transaction_ref
            inspected_prob = float(pred_row.fraud_probability)
            return {
                "model_id": mv.id,
                "model_version": mv.version,
                "algorithm": mv.algorithm,
                "global_method": global_res["method_label"],
                "global_is_shap": global_res["is_shap"],
                "global_importance": global_res["importance_df"].head(15).to_dict(orient="records"),
                "local_tx_ref": inspected_ref,
                "local_probability": inspected_prob,
                "local_method": local_expl["method_label"],
                "local_is_shap": local_expl["is_shap"],
                "local_base_value": local_expl["base_value"],
                "local_contributions": local_expl["top_contributions_df"].to_dict(orient="records"),
                "human_reasons": local_expl["human_reasons"],
            }

    # Default: explain highest-risk held-out transaction
    top_idx = int(np.argmax(artifact.y_test_score)) if len(artifact.y_test_score) > 0 else 0
    local_expl = explain_single_prediction(artifact, artifact.X_test_transformed[top_idx], top_k=10)
    inspected_prob = float(artifact.y_test_score[top_idx]) if len(artifact.y_test_score) > 0 else 0.0
    if not artifact.test_metadata_df.empty and "nameOrig" in artifact.test_metadata_df.columns:
        inspected_ref = str(artifact.test_metadata_df.iloc[top_idx]["nameOrig"])

    return {
        "model_id": mv.id,
        "model_version": mv.version,
        "algorithm": mv.algorithm,
        "global_method": global_res["method_label"],
        "global_is_shap": global_res["is_shap"],
        "global_importance": global_res["importance_df"].head(15).to_dict(orient="records"),
        "local_tx_ref": inspected_ref,
        "local_probability": round(inspected_prob, 4),
        "local_method": local_expl["method_label"],
        "local_is_shap": local_expl["is_shap"],
        "local_base_value": local_expl["base_value"],
        "local_contributions": local_expl["top_contributions_df"].to_dict(orient="records"),
        "human_reasons": local_expl["human_reasons"],
    }
