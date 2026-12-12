"""ML Workbench service: training, experiment comparison, tuning, calibration, and registry saving."""

from __future__ import annotations

import threading
import uuid
from typing import Any

from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.db.models import DatasetRecord, ExperimentRun
from backend.app.schemas.api import TrainExperimentRequest
from backend.app.services.audit_service import record_audit_event
from backend.app.services.dataset_service import load_dataset_df
from backend.app.services.registry_service import save_model_version, serialize_model_version
from src.workbench import (
    TASK_ANOMALY,
    TASK_BINARY,
    TASK_REGRESSION,
    WorkbenchConfig,
    WorkbenchExperimentResult,
    run_workbench_experiment,
)

# Prevent duplicate concurrent training runs on the same workspace+dataset
_TRAINING_LOCKS: dict[str, threading.Lock] = {}
_LOCK_GUARD = threading.Lock()


def _get_lock(key: str) -> threading.Lock:
    with _LOCK_GUARD:
        if key not in _TRAINING_LOCKS:
            _TRAINING_LOCKS[key] = threading.Lock()
        return _TRAINING_LOCKS[key]


def _rank_key(res: WorkbenchExperimentResult) -> float:
    m = res.metrics
    if res.task_type == TASK_BINARY:
        return float(m.get("pr_auc", 0.0))
    if res.task_type == TASK_REGRESSION:
        return float(m.get("r2", -1e9))
    if res.task_type == TASK_ANOMALY:
        return float(m.get("f1_score", m.get("mean_anomaly_score", 0.0)))
    return float(m.get("f1_score", 0.0))


def serialize_experiment(exp: ExperimentRun) -> dict[str, Any]:
    return {
        "id": exp.id,
        "workspace_id": exp.workspace_id,
        "dataset_id": exp.dataset_id,
        "model_name": exp.model_name,
        "task_type": exp.task_type,
        "model_version": exp.model_version,
        "split_strategy": exp.split_strategy,
        "feature_config": exp.feature_config,
        "hyperparameters": exp.hyperparameters,
        "metrics": exp.metrics,
        "cv_summary": exp.cv_summary,
        "tuning_summary": exp.tuning_summary,
        "calibration_summary": exp.calibration_summary,
        "training_duration_sec": exp.training_duration_sec,
        "is_selected": exp.is_selected,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
    }


def list_experiments(db: Session, workspace_id: str = "ws_default") -> list[dict[str, Any]]:
    rows = (
        db.query(ExperimentRun)
        .filter(ExperimentRun.workspace_id == workspace_id)
        .order_by(desc(ExperimentRun.created_at))
        .limit(100)
        .all()
    )
    return [serialize_experiment(r) for r in rows]


def execute_workbench_training(
    db: Session,
    req: TrainExperimentRequest,
    actor: str = "analyst",
) -> dict[str, Any]:
    """Execute training for one or more models, store experiments, and register best model."""
    lock = _get_lock(f"{req.workspace_id}:{req.dataset_id}")
    if not lock.acquire(blocking=False):
        raise RuntimeError("A training run is already in progress for this dataset. Please wait for completion.")

    try:
        ds = db.query(DatasetRecord).filter(DatasetRecord.id == req.dataset_id).first()
        if ds is None:
            raise ValueError("Selected dataset was not found.")

        df = load_dataset_df(ds)
        cfg = WorkbenchConfig(
            task_type=req.task_type,
            target_col=req.target_col,
            identifier_cols=req.identifier_cols,
            excluded_cols=req.excluded_cols,
            datetime_cols=req.datetime_cols,
            split_mode=req.split_mode,
            time_col=req.time_col,
            test_size=req.test_size,
            numeric_imputer=req.numeric_imputer,
            numeric_scaler=req.numeric_scaler,
            clip_outliers=req.clip_outliers,
            categorical_encoder=req.categorical_encoder,
            feature_selection=req.feature_selection,
            max_features=req.max_features,
            apply_feature_engineering=req.apply_feature_engineering,
            use_smote=req.use_smote,
            calibration_method=req.calibration_method,
            tuning_mode=req.tuning_mode,
            tuning_budget=req.tuning_budget,
            run_cv=req.run_cv,
            contamination=req.contamination,
            decision_threshold=req.decision_threshold,
            fp_cost=req.fp_cost,
            fn_cost=req.fn_cost,
        )

        results = run_workbench_experiment(df=df, model_names=req.model_names, cfg=cfg)
        results.sort(key=_rank_key, reverse=True)

        saved_exps: list[dict[str, Any]] = []
        registered_model = None

        for idx, res in enumerate(results):
            exp_id = f"exp_{uuid.uuid4().hex[:12]}"
            is_best = idx == 0
            compact_metrics = {k: v for k, v in res.metrics.items() if k != "classification_report"}
            feature_cfg = {
                "raw_input_columns": res.raw_input_columns,
                "selected_features": res.feature_names_out,
                "excluded_cols": res.excluded_cols,
                "numeric_scaler": req.numeric_scaler,
                "categorical_encoder": req.categorical_encoder,
                "feature_selection": req.feature_selection,
                "use_smote": req.use_smote,
                "calibration_method": req.calibration_method,
                "apply_feature_engineering": req.apply_feature_engineering,
            }

            exp_row = ExperimentRun(
                id=exp_id,
                workspace_id=req.workspace_id,
                dataset_id=req.dataset_id,
                model_name=res.model_name,
                task_type=res.task_type,
                model_version="staged",
                split_strategy=res.split_strategy,
                feature_config=feature_cfg,
                hyperparameters=res.hyperparameters,
                metrics=compact_metrics,
                cv_summary=res.cv_summary,
                tuning_summary=res.tuning_summary,
                calibration_summary=res.calibration_summary,
                training_duration_sec=res.training_time_sec,
                is_selected=is_best,
            )
            db.add(exp_row)
            db.commit()
            db.refresh(exp_row)

            if is_best and req.auto_register_best:
                mv = save_model_version(
                    db=db,
                    workspace_id=req.workspace_id,
                    dataset_id=req.dataset_id,
                    experiment_id=exp_id,
                    result=res,
                    activate=True,
                    actor=actor,
                )
                exp_row.model_version = mv.version
                db.commit()
                db.refresh(exp_row)
                registered_model = serialize_model_version(mv)

            saved_exps.append(serialize_experiment(exp_row))

        record_audit_event(
            db=db,
            workspace_id=req.workspace_id,
            actor=actor,
            action_type="TRAINING_COMPLETED",
            entity_type="dataset",
            entity_id=req.dataset_id,
            details={
                "models": req.model_names,
                "task_type": req.task_type,
                "best_model": results[0].model_name if results else None,
            },
        )

        return {
            "experiments": saved_exps,
            "registered_model": registered_model,
            "best_model_name": results[0].model_name if results else None,
        }
    finally:
        lock.release()
