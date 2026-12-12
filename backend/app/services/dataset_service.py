"""Dataset ingestion, schema intelligence, preview, and EDA generation."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.core.config import DATASETS_STORAGE_DIR, MAX_UPLOAD_BYTES
from backend.app.db.models import DatasetRecord
from backend.app.services.audit_service import record_audit_event
from src.dataset_intelligence import analyze_dataset_schema, load_tabular_file


def _safe_dataset_path(filename: str) -> Path:
    clean_name = Path(filename).name
    resolved = (DATASETS_STORAGE_DIR / clean_name).resolve()
    if resolved.parent != DATASETS_STORAGE_DIR.resolve():
        raise ValueError("Invalid dataset storage path.")
    return resolved


def ingest_dataframe(
    db: Session,
    workspace_id: str,
    name: str,
    df: pd.DataFrame,
    file_format: str = "csv",
    file_size_bytes: int = 0,
    is_synthetic_demo: bool = False,
    actor: str = "system",
) -> DatasetRecord:
    """Persist DataFrame as Parquet, run intelligent schema inference, and store metadata."""
    dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
    storage_filename = f"{dataset_id}.parquet"
    storage_path = _safe_dataset_path(storage_filename)

    # Ensure string columns normalize cleanly for Parquet storage
    save_df = df.copy()
    for col in save_df.columns:
        if not pd.api.types.is_numeric_dtype(save_df[col]) and not pd.api.types.is_datetime64_any_dtype(save_df[col]) and not pd.api.types.is_bool_dtype(save_df[col]):
            save_df[col] = save_df[col].where(save_df[col].isna(), save_df[col].astype(str))
    save_df.to_parquet(storage_path, index=False)

    if file_size_bytes <= 0:
        file_size_bytes = int(storage_path.stat().st_size)

    schema_report = analyze_dataset_schema(df, dataset_name=name)
    default_wizard = {
        "task_type": schema_report["recommended_task"],
        "target_col": schema_report["recommended_target"],
        "identifier_cols": schema_report["identifier_columns"],
        "excluded_cols": schema_report["leakage_columns"],
        "datetime_cols": schema_report["datetime_columns"],
        "split_mode": "chronological" if schema_report["recommended_time_column"] else (
            "stratified" if "classification" in schema_report["recommended_task"] else "random"
        ),
        "time_col": schema_report["recommended_time_column"],
        "test_size": 0.20,
    }

    rec = DatasetRecord(
        id=dataset_id,
        workspace_id=workspace_id,
        name=name,
        file_format=file_format,
        storage_filename=storage_filename,
        file_size_bytes=file_size_bytes,
        rows=schema_report["rows"],
        columns=schema_report["columns"],
        quality_score=schema_report["quality_score"],
        is_synthetic_demo=is_synthetic_demo,
        schema_report=schema_report,
        wizard_config=default_wizard,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    record_audit_event(
        db=db,
        workspace_id=workspace_id,
        actor=actor,
        action_type="DATASET_INGESTED",
        entity_type="dataset",
        entity_id=rec.id,
        details={"name": name, "rows": rec.rows, "columns": rec.columns, "quality_score": rec.quality_score},
    )
    return rec


def ingest_uploaded_bytes(
    db: Session,
    workspace_id: str,
    filename: str,
    raw_bytes: bytes,
    actor: str = "analyst",
) -> DatasetRecord:
    """Validate and ingest uploaded CSV, Excel (.xlsx), or Parquet bytes."""
    df, size_bytes = load_tabular_file(raw_bytes, filename=filename, max_bytes=MAX_UPLOAD_BYTES)
    ext = Path(filename).suffix.lower().lstrip(".") or "csv"
    return ingest_dataframe(
        db=db,
        workspace_id=workspace_id,
        name=Path(filename).name,
        df=df,
        file_format=ext,
        file_size_bytes=size_bytes,
        is_synthetic_demo=False,
        actor=actor,
    )


def load_dataset_df(rec: DatasetRecord) -> pd.DataFrame:
    """Load stored dataset DataFrame from Parquet storage."""
    path = _safe_dataset_path(rec.storage_filename)
    if not path.exists():
        raise ValueError("Stored dataset file is missing.")
    return pd.read_parquet(path)


def serialize_dataset(rec: DatasetRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "workspace_id": rec.workspace_id,
        "name": rec.name,
        "file_format": rec.file_format,
        "file_size_bytes": rec.file_size_bytes,
        "rows": rec.rows,
        "columns": rec.columns,
        "quality_score": rec.quality_score,
        "is_synthetic_demo": rec.is_synthetic_demo,
        "schema_report": rec.schema_report,
        "wizard_config": rec.wizard_config,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
    }


def list_datasets(db: Session, workspace_id: str = "ws_default") -> list[dict[str, Any]]:
    rows = (
        db.query(DatasetRecord)
        .filter(DatasetRecord.workspace_id == workspace_id)
        .order_by(desc(DatasetRecord.created_at))
        .all()
    )
    return [serialize_dataset(r) for r in rows]


def get_dataset_preview(rec: DatasetRecord, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    df = load_dataset_df(rec)
    total = len(df)
    slice_df = df.iloc[offset : offset + limit].copy()
    # Convert NaN/NaT to None for strict JSON compliance
    records = slice_df.replace({np.nan: None}).to_dict(orient="records")
    return {
        "dataset_id": rec.id,
        "columns": list(df.columns),
        "total_rows": int(total),
        "rows": records,
    }


def compute_dataset_eda(rec: DatasetRecord, target_col: str | None = None) -> dict[str, Any]:
    """Compute real EDA summary payloads for interactive Recharts charts."""
    df = load_dataset_df(rec)
    schema = rec.schema_report or analyze_dataset_schema(df, rec.name)
    effective_target = target_col or (rec.wizard_config or {}).get("target_col") or schema.get("recommended_target")

    # 1. Missing values per column
    missing_summary = [
        {
            "column": col,
            "missing_pct": round(float(df[col].isna().mean() * 100.0), 2),
            "missing_count": int(df[col].isna().sum()),
        }
        for col in df.columns
    ]

    # 2. Target distribution
    target_distribution: list[dict[str, Any]] = []
    if effective_target and effective_target in df.columns and df[effective_target].dropna().nunique() <= 15:
        vc = df[effective_target].value_counts(dropna=True)
        total_non_null = max(1, int(vc.sum()))
        target_distribution = [
            {
                "label": str(k),
                "count": int(v),
                "pct": round(float(v) / total_non_null * 100.0, 2),
            }
            for k, v in vc.items()
        ]

    # 3. Categorical breakdown (first categorical column with <= 12 unique values)
    category_breakdown: list[dict[str, Any]] = []
    cat_col_used: str | None = None
    for c in schema.get("categorical_columns", []):
        if c in df.columns and 1 < df[c].nunique(dropna=True) <= 12:
            cat_col_used = c
            break
    if cat_col_used:
        grouped = df.groupby(cat_col_used, observed=False)
        for cat_val, grp in grouped:
            item: dict[str, Any] = {"category": str(cat_val), "count": int(len(grp))}
            if effective_target and effective_target in grp.columns and pd.api.types.is_numeric_dtype(grp[effective_target]):
                pos_count = int((pd.to_numeric(grp[effective_target], errors="coerce") == 1).sum())
                item["positive_count"] = pos_count
                item["positive_rate_pct"] = round(pos_count / max(1, len(grp)) * 100.0, 2)
            category_breakdown.append(item)

    # 4. Numeric histogram for primary amount/numeric column
    num_hist: list[dict[str, Any]] = []
    num_col_used = "amount" if "amount" in df.columns else (schema.get("numerical_columns") or [None])[0]
    if num_col_used and num_col_used in df.columns:
        vals = pd.to_numeric(df[num_col_used], errors="coerce").dropna()
        if len(vals) >= 5:
            plot_vals = np.log10(np.maximum(vals, 1.0)) if (vals.min() >= 0 and vals.max() > 1000) else vals
            counts, edges = np.histogram(plot_vals, bins=16)
            num_hist = [
                {
                    "bucket": f"{edges[i]:.1f}–{edges[i+1]:.1f}",
                    "count": int(counts[i]),
                }
                for i in range(len(counts))
            ]

    # 5. Numeric summary stats
    num_stats: list[dict[str, Any]] = []
    for c in schema.get("numerical_columns", [])[:12]:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if not s.empty:
                num_stats.append(
                    {
                        "column": c,
                        "mean": round(float(s.mean()), 2),
                        "median": round(float(s.median()), 2),
                        "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
                        "min": round(float(s.min()), 2),
                        "max": round(float(s.max()), 2),
                    }
                )

    # 6. Correlation matrix (up to 10 numeric columns)
    num_cols_corr = [c for c in schema.get("numerical_columns", []) if c in df.columns][:10]
    correlations: dict[str, Any] = {"columns": [], "matrix": []}
    if len(num_cols_corr) >= 2:
        corr_df = df[num_cols_corr].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0).round(2)
        correlations = {
            "columns": list(corr_df.columns),
            "matrix": corr_df.values.tolist(),
        }

    # 7. Time trend if step or datetime column exists
    time_series: list[dict[str, Any]] = []
    time_col = (rec.wizard_config or {}).get("time_col") or schema.get("recommended_time_column")
    if time_col and time_col in df.columns:
        temp = df.copy()
        if pd.api.types.is_numeric_dtype(temp[time_col]):
            temp["_bucket"] = (pd.to_numeric(temp[time_col], errors="coerce").fillna(0) // 24) * 24
        else:
            parsed = pd.to_datetime(temp[time_col], errors="coerce")
            temp["_bucket"] = parsed.dt.strftime("%Y-%m-%d").fillna("Unknown")
        grp = temp.groupby("_bucket", observed=False)
        for b_key, b_df in list(grp)[:40]:
            row: dict[str, Any] = {"bucket": str(b_key), "total": int(len(b_df))}
            if effective_target and effective_target in b_df.columns and pd.api.types.is_numeric_dtype(b_df[effective_target]):
                row["fraud"] = int((pd.to_numeric(b_df[effective_target], errors="coerce") == 1).sum())
            time_series.append(row)

    return {
        "dataset_id": rec.id,
        "target_col": effective_target,
        "missing_summary": missing_summary,
        "target_distribution": target_distribution,
        "category_column": cat_col_used,
        "category_breakdown": category_breakdown,
        "numeric_hist_column": num_col_used,
        "numeric_histogram": num_hist,
        "numeric_stats": num_stats,
        "correlations": correlations,
        "time_column": time_col,
        "time_series": time_series,
    }
