"""Model Registry & Lifecycle Management with checksum-verified artifact loading."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import joblib
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.core.config import MODELS_STORAGE_DIR
from backend.app.db.models import ModelVersion
from backend.app.services.audit_service import record_audit_event
from src.workbench import WorkbenchExperimentResult

# In-memory LRU cache keyed by (model_id, sha256)
_ARTIFACT_CACHE: dict[tuple[str, str], WorkbenchExperimentResult] = {}


def _compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_artifact_path(filename: str) -> Path:
    """Resolve model artifact path strictly inside MODELS_STORAGE_DIR."""
    clean_name = Path(filename).name
    resolved = (MODELS_STORAGE_DIR / clean_name).resolve()
    if resolved.parent != MODELS_STORAGE_DIR.resolve():
        raise ValueError("Invalid model artifact location.")
    return resolved


def save_model_version(
    db: Session,
    workspace_id: str,
    dataset_id: str,
    experiment_id: str | None,
    result: WorkbenchExperimentResult,
    activate: bool = True,
    actor: str = "system",
) -> ModelVersion:
    """Persist a trained model artifact with SHA-256 provenance and version numbering."""
    existing_count = db.query(ModelVersion).filter(ModelVersion.workspace_id == workspace_id).count()
    version_str = f"v{existing_count + 1}"
    model_id = f"mdl_{uuid.uuid4().hex[:12]}"
    artifact_filename = f"{model_id}.joblib"
    artifact_path = _safe_artifact_path(artifact_filename)

    joblib.dump(result, artifact_path, compress=3)
    checksum = _compute_sha256(artifact_path)

    if activate:
        db.query(ModelVersion).filter(
            ModelVersion.workspace_id == workspace_id,
            ModelVersion.status == "active",
        ).update({"status": "staged"})

    feature_schema = {
        "raw_input_columns": result.raw_input_columns,
        "expected_feature_columns": result.expected_feature_columns,
        "feature_names_out": result.feature_names_out,
        "numeric_columns": result.numeric_columns,
        "categorical_columns": result.categorical_columns,
        "datetime_cols": result.config.datetime_cols,
        "apply_feature_engineering": result.config.apply_feature_engineering,
        "target_col": result.target_col,
        "excluded_cols": result.excluded_cols,
        "class_labels": result.class_labels,
    }

    # Strip large arrays from stored DB JSON metrics for crisp API responses
    compact_metrics = {
        k: v
        for k, v in result.metrics.items()
        if k not in {"classification_report"}
    }

    mv = ModelVersion(
        id=model_id,
        workspace_id=workspace_id,
        dataset_id=dataset_id,
        experiment_id=experiment_id,
        version=version_str,
        algorithm=result.model_name,
        task_type=result.task_type,
        artifact_filename=artifact_filename,
        artifact_sha256=checksum,
        feature_schema=feature_schema,
        metrics=compact_metrics,
        status="active" if activate else "staged",
    )
    db.add(mv)
    db.commit()
    db.refresh(mv)

    _ARTIFACT_CACHE[(mv.id, mv.artifact_sha256)] = result

    record_audit_event(
        db=db,
        workspace_id=workspace_id,
        actor=actor,
        action_type="MODEL_REGISTERED",
        entity_type="model_version",
        entity_id=mv.id,
        details={"version": mv.version, "algorithm": mv.algorithm, "status": mv.status},
    )
    return mv


def get_model_record(
    db: Session,
    model_id: str | None = None,
    workspace_id: str = "ws_default",
) -> ModelVersion | None:
    """Fetch requested model version or the workspace's active model."""
    if model_id:
        return db.query(ModelVersion).filter(ModelVersion.id == model_id).first()
    active = (
        db.query(ModelVersion)
        .filter(ModelVersion.workspace_id == workspace_id, ModelVersion.status == "active")
        .order_by(desc(ModelVersion.created_at))
        .first()
    )
    if active:
        return active
    return (
        db.query(ModelVersion)
        .filter(ModelVersion.workspace_id == workspace_id)
        .order_by(desc(ModelVersion.created_at))
        .first()
    )


def load_model_artifact(
    db: Session,
    model_id: str | None = None,
    workspace_id: str = "ws_default",
) -> tuple[ModelVersion, WorkbenchExperimentResult]:
    """Safely load a registered model artifact after verifying path & SHA-256 integrity."""
    mv = get_model_record(db, model_id=model_id, workspace_id=workspace_id)
    if mv is None:
        raise ValueError("No trained model is registered in this workspace.")

    cache_key = (mv.id, mv.artifact_sha256)
    if cache_key in _ARTIFACT_CACHE:
        return mv, _ARTIFACT_CACHE[cache_key]

    artifact_path = _safe_artifact_path(mv.artifact_filename)
    if not artifact_path.exists():
        raise ValueError(f"Model artifact for version {mv.version} is missing from registry storage.")

    actual_hash = _compute_sha256(artifact_path)
    if actual_hash != mv.artifact_sha256:
        raise ValueError("Model artifact integrity verification failed (checksum mismatch).")

    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, WorkbenchExperimentResult):
        raise ValueError("Invalid model artifact structure.")

    _ARTIFACT_CACHE[cache_key] = artifact
    return mv, artifact


def list_model_versions(db: Session, workspace_id: str = "ws_default") -> list[dict[str, Any]]:
    """List all saved model versions in the workspace."""
    rows = (
        db.query(ModelVersion)
        .filter(ModelVersion.workspace_id == workspace_id)
        .order_by(desc(ModelVersion.created_at))
        .all()
    )
    return [serialize_model_version(r) for r in rows]


def serialize_model_version(mv: ModelVersion) -> dict[str, Any]:
    return {
        "id": mv.id,
        "workspace_id": mv.workspace_id,
        "dataset_id": mv.dataset_id,
        "experiment_id": mv.experiment_id,
        "version": mv.version,
        "algorithm": mv.algorithm,
        "task_type": mv.task_type,
        "feature_schema": mv.feature_schema,
        "metrics": mv.metrics,
        "status": mv.status,
        "created_at": mv.created_at.isoformat() if mv.created_at else None,
    }


def activate_model_version(db: Session, model_id: str, actor: str = "analyst") -> ModelVersion:
    """Promote or roll back to a specific model version."""
    mv = db.query(ModelVersion).filter(ModelVersion.id == model_id).first()
    if mv is None:
        raise ValueError("Model version not found.")

    db.query(ModelVersion).filter(
        ModelVersion.workspace_id == mv.workspace_id,
        ModelVersion.status == "active",
    ).update({"status": "staged"})

    mv.status = "active"
    db.commit()
    db.refresh(mv)

    record_audit_event(
        db=db,
        workspace_id=mv.workspace_id,
        actor=actor,
        action_type="MODEL_ACTIVATED",
        entity_type="model_version",
        entity_id=mv.id,
        details={"version": mv.version, "algorithm": mv.algorithm},
    )
    return mv


def delete_model_version(db: Session, model_id: str, actor: str = "analyst") -> None:
    """Delete a non-active saved model version and remove its artifact file."""
    mv = db.query(ModelVersion).filter(ModelVersion.id == model_id).first()
    if mv is None:
        raise ValueError("Model version not found.")
    if mv.status == "active":
        raise ValueError("Cannot delete the currently active model. Activate or roll back to another version first.")

    artifact_path = _safe_artifact_path(mv.artifact_filename)
    artifact_path.unlink(missing_ok=True)
    _ARTIFACT_CACHE.pop((mv.id, mv.artifact_sha256), None)

    workspace_id = mv.workspace_id
    version = mv.version
    db.delete(mv)
    db.commit()

    record_audit_event(
        db=db,
        workspace_id=workspace_id,
        actor=actor,
        action_type="MODEL_DELETED",
        entity_type="model_version",
        entity_id=model_id,
        details={"version": version},
    )
