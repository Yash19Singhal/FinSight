"""Audit trail persistence and query helpers."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.db.models import AuditLog


def record_audit_event(
    db: Session,
    workspace_id: str,
    actor: str,
    action_type: str,
    entity_type: str,
    entity_id: str,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    """Persist an immutable audit log entry."""
    entry = AuditLog(
        id=f"aud_{uuid.uuid4().hex[:12]}",
        workspace_id=workspace_id,
        actor=actor,
        action_type=action_type,
        entity_type=entity_type,
        entity_id=entity_id,
        details=details or {},
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def list_audit_logs(
    db: Session,
    workspace_id: str = "ws_default",
    action_type: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Return paginated audit log events."""
    q = db.query(AuditLog).filter(AuditLog.workspace_id == workspace_id)
    if action_type:
        q = q.filter(AuditLog.action_type == action_type)
    total = q.count()
    items = q.order_by(desc(AuditLog.created_at)).offset(offset).limit(limit).all()
    return [
        {
            "id": item.id,
            "workspace_id": item.workspace_id,
            "actor": item.actor,
            "action_type": item.action_type,
            "entity_type": item.entity_type,
            "entity_id": item.entity_id,
            "details": item.details,
            "created_at": item.created_at.isoformat() if item.created_at else None,
        }
        for item in items
    ], total
