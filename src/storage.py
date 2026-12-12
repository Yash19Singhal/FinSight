"""Lightweight SQLite persistence for predictions and model runs."""

from __future__ import annotations

import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH


def _resolve_db_path() -> Path:
    """Return a writable SQLite file path, falling back to temp dir if needed."""
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        test_file = DB_PATH.parent / ".write_probe"
        test_file.touch(exist_ok=True)
        test_file.unlink(missing_ok=True)
        return DB_PATH
    except Exception:
        return Path(tempfile.gettempdir()) / "finsight.db"


def _get_connection() -> sqlite3.Connection:
    db_file = _resolve_db_path()
    conn = sqlite3.connect(str(db_file), check_same_thread=False)
    return conn


def init_db() -> None:
    """Initialize FinSight SQLite tables if they do not exist."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                model_name TEXT NOT NULL,
                tx_type TEXT,
                amount REAL,
                oldbalance_org REAL,
                oldbalance_dest REAL,
                fraud_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                estimated_exposure REAL NOT NULL,
                actual_label INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                dataset_label TEXT NOT NULL,
                is_synthetic_demo INTEGER NOT NULL,
                pr_auc REAL NOT NULL,
                roc_auc REAL NOT NULL,
                precision_val REAL NOT NULL,
                recall_val REAL NOT NULL,
                f1_val REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_predictions(records: list[dict[str, Any]]) -> None:
    """Persist one or more scored transactions to SQLite."""
    if not records:
        return
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    for r in records:
        rows.append(
            (
                r.get("created_at", now_iso),
                str(r.get("source", "single")),
                str(r.get("model_name", "Unknown")),
                str(r.get("tx_type", "UNKNOWN")),
                float(r.get("amount", 0.0)),
                float(r.get("oldbalance_org", 0.0)),
                float(r.get("oldbalance_dest", 0.0)),
                float(r.get("fraud_probability", 0.0)),
                str(r.get("risk_level", "LOW")),
                str(r.get("recommended_action", "APPROVE")),
                float(r.get("estimated_exposure", 0.0)),
                None if r.get("actual_label") is None else int(r["actual_label"]),
            )
        )
    with _get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO prediction_logs (
                created_at, source, model_name, tx_type, amount,
                oldbalance_org, oldbalance_dest, fraud_probability,
                risk_level, recommended_action, estimated_exposure, actual_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def load_prediction_logs(limit: int = 2000) -> pd.DataFrame:
    """Fetch recent scored prediction records from SQLite."""
    init_db()
    with _get_connection() as conn:
        df = pd.read_sql_query(
            f"SELECT * FROM prediction_logs ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )
    return df


def log_model_run(
    model_name: str,
    dataset_label: str,
    is_synthetic_demo: bool,
    metrics: dict[str, Any],
) -> None:
    """Record a trained model evaluation run."""
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_runs (
                created_at, model_name, dataset_label, is_synthetic_demo,
                pr_auc, roc_auc, precision_val, recall_val, f1_val
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                model_name,
                dataset_label,
                int(is_synthetic_demo),
                float(metrics.get("pr_auc", 0.0)),
                float(metrics.get("roc_auc", 0.0)),
                float(metrics.get("precision", 0.0)),
                float(metrics.get("recall", 0.0)),
                float(metrics.get("f1_score", 0.0)),
            ),
        )
        conn.commit()


def load_model_runs(limit: int = 50) -> pd.DataFrame:
    """Fetch recent model training runs."""
    init_db()
    with _get_connection() as conn:
        return pd.read_sql_query(
            f"SELECT * FROM model_runs ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )


def clear_prediction_logs() -> None:
    """Clear stored prediction logs (for reset actions)."""
    init_db()
    with _get_connection() as conn:
        conn.execute("DELETE FROM prediction_logs")
        conn.commit()
