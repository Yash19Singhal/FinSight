"""Transaction Investigation & Analyst Decision Audit Trail service."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import desc, or_
from sqlalchemy.orm import Session

from backend.app.db.models import InvestigationNote, TransactionPrediction
from backend.app.schemas.api import InvestigationUpdateRequest
from backend.app.services.audit_service import record_audit_event


def _serialize_prediction_row(r: TransactionPrediction) -> dict[str, Any]:
    return {
        "id": r.id,
        "workspace_id": r.workspace_id,
        "transaction_ref": r.transaction_ref,
        "model_id": r.model_id,
        "model_version": r.model_version,
        "source": r.source,
        "tx_type": r.tx_type,
        "amount": round(float(r.amount), 2),
        "fraud_probability": round(float(r.fraud_probability), 4),
        "risk_level": r.risk_level,
        "recommended_action": r.recommended_action,
        "estimated_exposure": round(float(r.estimated_exposure), 2),
        "latency_ms": round(float(r.latency_ms), 2),
        "analyst_status": r.analyst_status,
        "analyst_action": r.analyst_action,
        "actual_label": r.actual_label,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


def list_predictions_paginated(
    db: Session,
    workspace_id: str = "ws_default",
    risk_level: str | None = None,
    analyst_status: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    """Return paginated, filterable transaction predictions."""
    q = db.query(TransactionPrediction).filter(TransactionPrediction.workspace_id == workspace_id)
    if risk_level and risk_level != "ALL":
        q = q.filter(TransactionPrediction.risk_level == risk_level)
    if analyst_status and analyst_status != "ALL":
        q = q.filter(TransactionPrediction.analyst_status == analyst_status)
    if search and search.strip():
        term = f"%{search.strip()}%"
        q = q.filter(
            or_(
                TransactionPrediction.transaction_ref.ilike(term),
                TransactionPrediction.tx_type.ilike(term),
                TransactionPrediction.model_version.ilike(term),
            )
        )

    total = q.count()
    offset = max(0, (page - 1) * page_size)
    items = (
        q.order_by(desc(TransactionPrediction.created_at))
        .offset(offset)
        .limit(page_size)
        .all()
    )
    return {
        "items": [_serialize_prediction_row(r) for r in items],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


def get_prediction_detail(db: Session, prediction_id: str) -> dict[str, Any]:
    """Fetch full prediction details, explanation payload, and analyst investigation notes."""
    row = db.query(TransactionPrediction).filter(TransactionPrediction.id == prediction_id).first()
    if row is None:
        raise ValueError("Transaction prediction record not found.")

    notes = (
        db.query(InvestigationNote)
        .filter(InvestigationNote.prediction_id == prediction_id)
        .order_by(desc(InvestigationNote.created_at))
        .all()
    )

    detail = _serialize_prediction_row(row)
    detail["input_payload"] = row.input_payload
    detail["explanation_summary"] = row.explanation_summary
    detail["notes"] = [
        {
            "id": n.id,
            "analyst_name": n.analyst_name,
            "decision": n.decision,
            "note": n.note,
            "created_at": n.created_at.isoformat() if n.created_at else None,
        }
        for n in notes
    ]
    return detail


def update_investigation(
    db: Session,
    prediction_id: str,
    req: InvestigationUpdateRequest,
) -> dict[str, Any]:
    """Update analyst disposition, confirm ground truth label if known, add note, and write audit log."""
    row = db.query(TransactionPrediction).filter(TransactionPrediction.id == prediction_id).first()
    if row is None:
        raise ValueError("Transaction prediction record not found.")

    prev_status = row.analyst_status
    row.analyst_status = req.analyst_status
    row.analyst_action = req.analyst_action
    if req.actual_label is not None:
        row.actual_label = req.actual_label
    elif req.analyst_status == "CONFIRMED_FRAUD":
        row.actual_label = 1
    elif req.analyst_status == "CONFIRMED_LEGIT":
        row.actual_label = 0

    if req.note.strip():
        note_entry = InvestigationNote(
            id=f"nte_{uuid.uuid4().hex[:12]}",
            prediction_id=prediction_id,
            analyst_name=req.analyst_name,
            decision=req.analyst_action,
            note=req.note.strip(),
        )
        db.add(note_entry)

    db.commit()
    db.refresh(row)

    record_audit_event(
        db=db,
        workspace_id=row.workspace_id,
        actor=req.analyst_name,
        action_type="INVESTIGATION_UPDATED",
        entity_type="transaction_prediction",
        entity_id=row.id,
        details={
            "transaction_ref": row.transaction_ref,
            "previous_status": prev_status,
            "new_status": row.analyst_status,
            "analyst_action": row.analyst_action,
            "actual_label": row.actual_label,
        },
    )
    return get_prediction_detail(db, prediction_id)
