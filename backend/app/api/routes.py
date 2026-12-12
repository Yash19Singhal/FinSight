"""REST API endpoints for FinSight 2.0."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.core.config import APP_VERSION, MAX_UPLOAD_BYTES
from backend.app.core.logging import logger
from backend.app.db.models import DatasetRecord, ExperimentRun, TransactionPrediction, Workspace
from backend.app.db.session import engine, get_db
from backend.app.schemas.api import (
    DatasetWizardConfigRequest,
    InvestigationUpdateRequest,
    SinglePredictionRequest,
    ThresholdAnalysisRequest,
    TrainExperimentRequest,
    WorkspaceCreateRequest,
)
from backend.app.services.audit_service import list_audit_logs, record_audit_event
from backend.app.services.dataset_service import (
    compute_dataset_eda,
    get_dataset_preview,
    ingest_dataframe,
    ingest_uploaded_bytes,
    list_datasets,
    load_dataset_df,
    serialize_dataset,
)
from backend.app.services.investigation_service import (
    get_prediction_detail,
    list_predictions_paginated,
    update_investigation,
)
from backend.app.services.monitoring_service import (
    evaluate_monitoring_upload,
    get_monitoring_dashboard,
)
from backend.app.services.prediction_service import (
    get_model_explainability,
    run_cost_threshold_analysis,
    score_bulk_upload,
    score_single_transaction,
)
from backend.app.services.registry_service import (
    activate_model_version,
    delete_model_version,
    list_model_versions,
    load_model_artifact,
    serialize_model_version,
)
from backend.app.services.workbench_service import execute_workbench_training, list_experiments
from src.data_loader import DatasetValidationError, generate_demo_paysim_data
from src.dataset_intelligence import check_schema_compatibility, load_tabular_file
from src.workbench import MODELS_BY_TASK, SMOTE_AVAILABLE, XGBOOST_AVAILABLE

router = APIRouter(prefix="/api/v1")


@router.get("/health", tags=["System"])
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": APP_VERSION,
        "database_dialect": engine.dialect.name,
        "xgboost_available": XGBOOST_AVAILABLE,
        "smote_available": SMOTE_AVAILABLE,
    }


@router.get("/overview", tags=["Overview"])
def get_overview(
    workspace_id: str = Query(default="ws_default"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    datasets = list_datasets(db, workspace_id=workspace_id)
    models = list_model_versions(db, workspace_id=workspace_id)
    experiments = list_experiments(db, workspace_id=workspace_id)
    monitoring = get_monitoring_dashboard(db, workspace_id=workspace_id)
    audit_items, _ = list_audit_logs(db, workspace_id=workspace_id, limit=8)
    preds_page = list_predictions_paginated(db, workspace_id=workspace_id, page=1, page_size=12)

    active_ds = datasets[0] if datasets else None
    active_model = next((m for m in models if m["status"] == "active"), models[0] if models else None)

    eda_payload: dict[str, Any] = {}
    if active_ds:
        ds_rec = db.query(DatasetRecord).filter(DatasetRecord.id == active_ds["id"]).first()
        if ds_rec:
            eda_payload = compute_dataset_eda(ds_rec)

    # Risk score distribution histogram across stored predictions + held-out eval scores
    risk_hist: list[dict[str, Any]] = []
    high_risk_exposure = 0.0
    fraud_detection_rate = 0.0
    total_analyzed = active_ds["rows"] if active_ds else 0

    try:
        _, artifact = load_model_artifact(db, workspace_id=workspace_id)
        scores = artifact.y_test_score
        counts, edges = __import__("numpy").histogram(scores, bins=10, range=(0.0, 1.0))
        risk_hist = [
            {"bucket": f"{int(edges[i]*100)}-{int(edges[i+1]*100)}%", "count": int(counts[i])}
            for i in range(len(counts))
        ]
        if "amount" in artifact.test_metadata_df.columns:
            amts = __import__("pandas").to_numeric(artifact.test_metadata_df["amount"], errors="coerce").fillna(0.0).to_numpy()
            high_mask = scores >= 0.70
            high_risk_exposure = round(float((scores[high_mask] * amts[high_mask]).sum()), 2)
        fraud_detection_rate = float(artifact.metrics.get("recall", 0.0))
    except Exception:
        pass

    # Model performance trend from experiment runs
    perf_trend = [
        {
            "label": f"{e['model_name'][:12]} ({e['created_at'][:10] if e['created_at'] else ''})",
            "pr_auc": e["metrics"].get("pr_auc", 0.0),
            "roc_auc": e["metrics"].get("roc_auc", 0.0),
            "f1_score": e["metrics"].get("f1_score", 0.0),
        }
        for e in reversed(experiments[:10])
    ]

    all_preds = (
        db.query(TransactionPrediction)
        .filter(TransactionPrediction.workspace_id == workspace_id)
        .order_by(desc(TransactionPrediction.fraud_probability))
        .limit(8)
        .all()
    )
    suspicious_top = [
        {
            "id": p.id,
            "transaction_ref": p.transaction_ref,
            "tx_type": p.tx_type,
            "amount": round(float(p.amount), 2),
            "fraud_probability": round(float(p.fraud_probability), 4),
            "risk_level": p.risk_level,
            "recommended_action": p.recommended_action,
            "analyst_status": p.analyst_status,
            "model_version": p.model_version,
        }
        for p in all_preds
    ]

    return {
        "kpis": {
            "transactions_analyzed": total_analyzed,
            "fraud_detection_rate": round(fraud_detection_rate * 100, 2),
            "high_risk_exposure": high_risk_exposure,
            "active_model_label": f"{active_model['algorithm']} ({active_model['version']})" if active_model else "None",
            "average_latency_ms": monitoring["average_latency_ms"],
            "data_drift_status": monitoring["drift"]["overall_data_drift_status"],
            "is_synthetic_demo": bool(active_ds["is_synthetic_demo"]) if active_ds else True,
        },
        "active_dataset": active_ds,
        "active_model": active_model,
        "charts": {
            "time_series": eda_payload.get("time_series", []),
            "risk_distribution": risk_hist,
            "target_distribution": eda_payload.get("target_distribution", []),
            "category_breakdown": eda_payload.get("category_breakdown", []),
            "model_performance_trend": perf_trend,
        },
        "recent_suspicious_transactions": suspicious_top,
        "recent_experiments": experiments[:6],
        "recent_analyst_actions": audit_items,
        "recent_predictions": preds_page["items"][:6],
    }


# ---------------- Workspaces ---------------- #
@router.get("/workspaces", tags=["Workspaces"])
def get_workspaces(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(Workspace).order_by(Workspace.created_at).all()
    return [
        {
            "id": w.id,
            "name": w.name,
            "description": w.description,
            "created_at": w.created_at.isoformat() if w.created_at else None,
        }
        for w in rows
    ]


@router.post("/workspaces", tags=["Workspaces"])
def create_workspace(req: WorkspaceCreateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    ws = Workspace(
        id=f"ws_{uuid.uuid4().hex[:10]}",
        name=req.name.strip(),
        description=req.description.strip(),
    )
    db.add(ws)
    db.commit()
    db.refresh(ws)
    record_audit_event(db, ws.id, "analyst", "WORKSPACE_CREATED", "workspace", ws.id, {"name": ws.name})
    return {"id": ws.id, "name": ws.name, "description": ws.description}


# ---------------- Datasets ---------------- #
@router.get("/datasets", tags=["Datasets"])
def get_datasets(workspace_id: str = Query(default="ws_default"), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return list_datasets(db, workspace_id=workspace_id)


@router.post("/datasets/upload", tags=["Datasets"])
async def upload_dataset(
    workspace_id: str = Form(default="ws_default"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured upload size limit.")
    try:
        rec = ingest_uploaded_bytes(
            db=db,
            workspace_id=workspace_id,
            filename=file.filename or "upload.csv",
            raw_bytes=raw_bytes,
        )
        return serialize_dataset(rec)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Dataset upload failed: {type(exc).__name__}")
        raise HTTPException(status_code=400, detail="Unable to process uploaded dataset file.") from exc


@router.post("/datasets/demo", tags=["Datasets"])
def generate_demo_dataset(
    workspace_id: str = Query(default="ws_default"),
    n_rows: int = Query(default=12000, ge=500, le=30000),
    seed: int = Query(default=42, ge=1, le=9999),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    demo_df = generate_demo_paysim_data(n_rows=n_rows, seed=seed)
    rec = ingest_dataframe(
        db=db,
        workspace_id=workspace_id,
        name=f"paysim_synthetic_demo_{n_rows}.csv",
        df=demo_df,
        file_format="csv",
        is_synthetic_demo=True,
        actor="analyst",
    )
    return serialize_dataset(rec)


@router.get("/datasets/{dataset_id}", tags=["Datasets"])
def get_dataset_detail(dataset_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rec = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return serialize_dataset(rec)


@router.get("/datasets/{dataset_id}/preview", tags=["Datasets"])
def preview_dataset(
    dataset_id: str,
    limit: int = Query(default=40, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rec = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return get_dataset_preview(rec, limit=limit, offset=offset)


@router.get("/datasets/{dataset_id}/eda", tags=["Datasets"])
def dataset_eda(
    dataset_id: str,
    target_col: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rec = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return compute_dataset_eda(rec, target_col=target_col)


@router.put("/datasets/{dataset_id}/wizard", tags=["Datasets"])
def save_wizard_config(
    dataset_id: str,
    req: DatasetWizardConfigRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rec = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = load_dataset_df(rec)
    if req.task_type != "anomaly_detection":
        if not req.target_col or req.target_col not in df.columns:
            raise HTTPException(status_code=400, detail="Supervised tasks require an existing target column.")
        if req.task_type == "binary_classification" and df[req.target_col].dropna().nunique() != 2:
            raise HTTPException(status_code=400, detail=f"Target column '{req.target_col}' must have exactly 2 unique values for binary classification.")
        if req.task_type == "multiclass_classification" and df[req.target_col].dropna().nunique() < 2:
            raise HTTPException(status_code=400, detail=f"Target column '{req.target_col}' needs at least 2 classes.")

    excluded = set(req.excluded_cols) | set(req.identifier_cols)
    if req.target_col:
        excluded.add(req.target_col)
    usable = [c for c in df.columns if c not in excluded]
    if not usable:
        raise HTTPException(status_code=400, detail="At least one feature column must remain after exclusions.")

    rec.wizard_config = req.model_dump()
    db.commit()
    db.refresh(rec)
    record_audit_event(db, rec.workspace_id, "analyst", "DATASET_CONFIGURED", "dataset", rec.id, {"task_type": req.task_type, "target_col": req.target_col})
    return serialize_dataset(rec)


@router.post("/datasets/compatibility-check", tags=["Datasets"])
async def check_dataset_compatibility(
    workspace_id: str = Form(default="ws_default"),
    model_id: str | None = Form(default=None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        mv, artifact = load_model_artifact(db, model_id=model_id, workspace_id=workspace_id)
        raw_bytes = await file.read()
        df, _ = load_tabular_file(raw_bytes, filename=file.filename or "batch.csv", max_bytes=MAX_UPLOAD_BYTES)
        compat = check_schema_compatibility(df, artifact.raw_input_columns)
        compat["model_id"] = mv.id
        compat["model_version"] = mv.version
        compat["algorithm"] = mv.algorithm
        compat["required_columns"] = artifact.raw_input_columns
        return compat
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------- Workbench & Experiments ---------------- #
@router.get("/workbench/options", tags=["ML Workbench"])
def workbench_options() -> dict[str, Any]:
    return {
        "models_by_task": MODELS_BY_TASK,
        "smote_available": SMOTE_AVAILABLE,
        "xgboost_available": XGBOOST_AVAILABLE,
        "preprocessing_options": {
            "numeric_imputers": ["median", "mean"],
            "numeric_scalers": ["standard", "robust", "none"],
            "categorical_encoders": ["onehot", "ordinal"],
            "feature_selection": ["none", "correlation", "mutual_info", "model_importance"],
            "calibration_methods": ["none", "platt", "isotonic"],
            "tuning_modes": ["none", "random", "grid"],
        },
    }


@router.post("/workbench/train", tags=["ML Workbench"])
def train_workbench_models(req: TrainExperimentRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return execute_workbench_training(db=db, req=req, actor="analyst")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"Training failure: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=400, detail="Model training failed with the selected dataset/configuration.") from exc


@router.get("/experiments", tags=["Experiments"])
def get_experiments(workspace_id: str = Query(default="ws_default"), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return list_experiments(db, workspace_id=workspace_id)


# ---------------- Model Registry ---------------- #
@router.get("/models", tags=["Model Registry"])
def get_models(workspace_id: str = Query(default="ws_default"), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return list_model_versions(db, workspace_id=workspace_id)


@router.post("/models/{model_id}/activate", tags=["Model Registry"])
def activate_model(model_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        mv = activate_model_version(db, model_id=model_id)
        return serialize_model_version(mv)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/models/{model_id}", tags=["Model Registry"])
def remove_model(model_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    try:
        delete_model_version(db, model_id=model_id)
        return {"status": "deleted", "model_id": model_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------- Predictions, Decisions & Explainability ---------------- #
@router.post("/predictions/single", tags=["Predictions"])
def predict_single(req: SinglePredictionRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return score_single_transaction(db=db, req=req, persist=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predictions/bulk", tags=["Predictions"])
async def predict_bulk(
    workspace_id: str = Form(default="ws_default"),
    model_id: str | None = Form(default=None),
    low_threshold: float = Form(default=0.20),
    high_threshold: float = Form(default=0.70),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds maximum upload limit.")
    try:
        return score_bulk_upload(
            db=db,
            workspace_id=workspace_id,
            model_id=model_id or None,
            filename=file.filename or "batch.csv",
            raw_bytes=raw_bytes,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        )
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/decisions/threshold-analysis", tags=["Decision Engine"])
def threshold_analysis(
    req: ThresholdAnalysisRequest,
    workspace_id: str = Query(default="ws_default"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return run_cost_threshold_analysis(db=db, req=req, workspace_id=workspace_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/explainability", tags=["Explainability"])
def get_explainability(
    workspace_id: str = Query(default="ws_default"),
    model_id: str | None = Query(default=None),
    prediction_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_model_explainability(db=db, workspace_id=workspace_id, model_id=model_id, prediction_id=prediction_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------- Monitoring & Drift ---------------- #
@router.get("/monitoring", tags=["Monitoring"])
def monitoring_overview(
    workspace_id: str = Query(default="ws_default"),
    model_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return get_monitoring_dashboard(db=db, workspace_id=workspace_id, model_id=model_id)


@router.post("/monitoring/evaluate-batch", tags=["Monitoring"])
async def monitoring_evaluate_batch(
    workspace_id: str = Form(default="ws_default"),
    model_id: str | None = Form(default=None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        return evaluate_monitoring_upload(
            db=db,
            workspace_id=workspace_id,
            model_id=model_id or None,
            filename=file.filename or "monitoring.csv",
            raw_bytes=raw_bytes,
        )
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------- Transaction Investigation & Audit Trail ---------------- #
@router.get("/investigations", tags=["Investigations"])
def list_investigations(
    workspace_id: str = Query(default="ws_default"),
    risk_level: str | None = Query(default=None),
    analyst_status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=5, le=100),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return list_predictions_paginated(
        db=db,
        workspace_id=workspace_id,
        risk_level=risk_level,
        analyst_status=analyst_status,
        search=search,
        page=page,
        page_size=page_size,
    )


@router.get("/investigations/{prediction_id}", tags=["Investigations"])
def investigation_detail(prediction_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return get_prediction_detail(db=db, prediction_id=prediction_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/investigations/{prediction_id}", tags=["Investigations"])
def investigation_update(
    prediction_id: str,
    req: InvestigationUpdateRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return update_investigation(db=db, prediction_id=prediction_id, req=req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/audit-logs", tags=["Audit Trail"])
def get_audit_logs(
    workspace_id: str = Query(default="ws_default"),
    action_type: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    items, total = list_audit_logs(db=db, workspace_id=workspace_id, action_type=action_type, limit=limit, offset=offset)
    return {"items": items, "total": total}
