"""Bootstrap initial workspace, synthetic PaySim demo dataset, baseline models, and real scored telemetry."""

from __future__ import annotations

import uuid

import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.logging import logger
from backend.app.db.models import DatasetRecord, ModelVersion, TransactionPrediction, Workspace
from backend.app.schemas.api import SinglePredictionRequest, TrainExperimentRequest
from backend.app.services.dataset_service import ingest_dataframe
from backend.app.services.prediction_service import score_single_transaction
from backend.app.services.registry_service import load_model_artifact
from backend.app.services.workbench_service import execute_workbench_training
from src.data_loader import generate_demo_paysim_data, suggest_excluded_columns
from src.workbench import MODELS_BY_TASK, TASK_BINARY


def ensure_demo_workspace_initialized(db: Session) -> None:
    """Create default workspace, PaySim synthetic dataset, baseline models, and real initial scored predictions."""
    ws = db.query(Workspace).filter(Workspace.id == "ws_default").first()
    if ws is None:
        ws = Workspace(
            id="ws_default",
            name="Enterprise Fraud Ops",
            description="Default FinSight workspace featuring the synthetic PaySim benchmark and universal dataset support.",
        )
        db.add(ws)
        db.commit()

    has_dataset = db.query(DatasetRecord).filter(DatasetRecord.workspace_id == "ws_default").first()
    if has_dataset is None:
        logger.info("Bootstrapping synthetic PaySim demo dataset (12,000 rows)...")
        demo_df = generate_demo_paysim_data(n_rows=12000, seed=42)
        ds = ingest_dataframe(
            db=db,
            workspace_id="ws_default",
            name="paysim_synthetic_demo.csv",
            df=demo_df,
            file_format="csv",
            is_synthetic_demo=True,
            actor="bootstrap",
        )
    else:
        ds = has_dataset

    has_model = db.query(ModelVersion).filter(ModelVersion.workspace_id == "ws_default").first()
    if has_model is None:
        logger.info("Training baseline FinSight 2.0 models on synthetic PaySim demo...")
        excluded = suggest_excluded_columns(generate_demo_paysim_data(n_rows=100, seed=42), "isFraud")
        avail = [m for m in ["XGBoost", "Random Forest", "Logistic Regression"] if m in MODELS_BY_TASK[TASK_BINARY]]
        req = TrainExperimentRequest(
            workspace_id="ws_default",
            dataset_id=ds.id,
            task_type=TASK_BINARY,
            target_col="isFraud",
            identifier_cols=["nameOrig", "nameDest"],
            excluded_cols=excluded,
            split_mode="chronological",
            time_col="step",
            test_size=0.20,
            model_names=avail,
            run_cv=False,
            auto_register_best=True,
        )
        execute_workbench_training(db=db, req=req, actor="bootstrap")

    has_preds = db.query(TransactionPrediction).filter(TransactionPrediction.workspace_id == "ws_default").first()
    if has_preds is None:
        try:
            mv, artifact = load_model_artifact(db, workspace_id="ws_default")
            meta = artifact.test_metadata_df
            probs = artifact.y_test_score
            # Score 10 held-out transactions (mix of highest risk and typical legit) via real model inference
            top_idx = np.argsort(-probs)[:6].tolist()
            legit_idx = np.argsort(probs)[:4].tolist()
            for idx in top_idx + legit_idx:
                row = meta.iloc[idx]
                payload = {
                    col: (None if row[col] != row[col] else (float(row[col]) if isinstance(row[col], (int, float, np.number)) else str(row[col])))
                    for col in artifact.raw_input_columns
                    if col in row
                }
                tx_ref = str(row.get("nameOrig") or f"TX-{uuid.uuid4().hex[:8].upper()}")
                score_single_transaction(
                    db=db,
                    req=SinglePredictionRequest(
                        workspace_id="ws_default",
                        model_id=mv.id,
                        transaction_ref=tx_ref,
                        features=payload,
                        low_threshold=0.20,
                        high_threshold=0.70,
                    ),
                    persist=True,
                )
        except Exception as exc:
            logger.warning(f"Skipped initial sample scoring: {exc}")
