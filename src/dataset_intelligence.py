"""Universal Dataset Intelligence Engine: multi-format loading, schema inference, quality scoring, and compatibility checks."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_EXCLUDED_COLUMNS
from src.data_loader import DatasetValidationError


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".parquet"}


def load_tabular_file(
    source: Any,
    filename: str | None = None,
    max_bytes: int = 100 * 1024 * 1024,
    max_rows: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Safely load CSV, Excel (.xlsx), or Parquet into a DataFrame with size checks.

    Never executes uploaded files. Returns (DataFrame, byte_size).
    """
    if source is None:
        raise DatasetValidationError("No file was provided.")

    ext = Path(filename or (getattr(source, "name", "") or "upload.csv")).suffix.lower()
    if ext and ext not in SUPPORTED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported file format '{ext}'. Supported formats: CSV (.csv), Excel (.xlsx), Parquet (.parquet)."
        )

    raw_bytes: bytes
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetValidationError(f"File not found: {path.name}")
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
    else:
        raise DatasetValidationError("Unsupported file source object.")

    byte_size = len(raw_bytes)
    if byte_size == 0:
        raise DatasetValidationError("Uploaded file is empty (0 bytes).")
    if byte_size > max_bytes:
        raise DatasetValidationError(
            f"File size ({byte_size / (1024 * 1024):.1f} MB) exceeds configured limit ({max_bytes / (1024 * 1024):.0f} MB)."
        )

    bio = io.BytesIO(raw_bytes)
    try:
        if ext == ".parquet":
            df = pd.read_parquet(bio)
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(bio, engine="openpyxl")
        else:
            df = pd.read_csv(bio, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The uploaded file has no data or headers.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError(f"Malformed tabular syntax: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetValidationError("File is not valid UTF-8 CSV. Export as UTF-8 CSV, XLSX, or Parquet.") from exc
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse tabular file: {exc}") from exc

    if max_rows is not None and max_rows > 0 and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()

    if df.empty or len(df.columns) == 0:
        raise DatasetValidationError("Dataset contains zero rows or zero columns.")

    df.columns = [str(c).strip() for c in df.columns]
    return df, byte_size


def _looks_like_datetime(series: pd.Series, col_name: str) -> bool:
    """Heuristically detect datetime columns without misclassifying plain integers."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    # Require date/time punctuation or strong column name hint
    low = col_name.lower()
    has_sep = sample.str.contains(r"[-/:T]", regex=True).mean() > 0.6
    name_hint = any(tok in low for tok in ("date", "time", "timestamp", "created", "updated", "_at"))
    if not (has_sep or name_hint):
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return float(parsed.notna().mean()) >= 0.75
    except Exception:
        return False


def analyze_dataset_schema(df: pd.DataFrame, dataset_name: str = "dataset.csv") -> dict[str, Any]:
    """Inspect any uploaded dataset and return a structured schema & quality intelligence report."""
    n_rows = int(len(df))
    n_cols = int(len(df.columns))

    numerical_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []
    identifier_cols: list[str] = []
    high_missing_cols: list[str] = []
    constant_cols: list[str] = []
    leakage_cols: list[str] = []
    column_profiles: list[dict[str, Any]] = []

    for col in df.columns:
        s = df[col]
        low = col.lower()
        missing_count = int(s.isna().sum())
        missing_pct = round(float(missing_count / max(1, n_rows) * 100.0), 2)
        nunique = int(s.nunique(dropna=True))
        unique_ratio = float(nunique / max(1, n_rows))

        if missing_pct >= 40.0:
            high_missing_cols.append(col)
        if nunique <= 1:
            constant_cols.append(col)

        # Type classification
        if _looks_like_datetime(s, col):
            inferred_kind = "datetime"
            datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            inferred_kind = "numerical"
            numerical_cols.append(col)
        else:
            inferred_kind = "categorical"
            categorical_cols.append(col)

        # Identifier detection
        is_id_name = (
            low in {"id", "tx_id", "transaction_id", "account_id", "user_id", "customer_id", "uuid", "nameorig", "namedest"}
            or low.endswith("_id")
            or low.startswith("id_")
        )
        is_high_card_id = inferred_kind == "categorical" and n_rows >= 30 and unique_ratio > 0.85 and nunique > 25
        is_seq_int_id = is_id_name and inferred_kind == "numerical" and unique_ratio > 0.90
        if is_id_name or is_high_card_id or is_seq_int_id:
            identifier_cols.append(col)

        # Leakage detection
        if (
            low in DEFAULT_EXCLUDED_COLUMNS
            or low.startswith("newbalance")
            or low.startswith("post_")
            or "flagged" in low
            or low.endswith("_after")
        ):
            if col not in leakage_cols:
                leakage_cols.append(col)

        sample_vals = [str(v) for v in s.dropna().head(3).tolist()]
        column_profiles.append(
            {
                "name": col,
                "raw_dtype": str(s.dtype),
                "inferred_type": inferred_kind,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": nunique,
                "unique_ratio": round(unique_ratio, 4),
                "is_identifier": col in identifier_cols,
                "is_constant": col in constant_cols,
                "is_high_missing": col in high_missing_cols,
                "is_potential_leakage": col in leakage_cols,
                "sample_values": sample_vals,
            }
        )

    # Candidate target detection
    target_candidates: list[str] = []
    priority_names = ("isfraud", "is_fraud", "fraud", "target", "label", "class", "default", "churn", "y")
    for col in df.columns:
        if col in identifier_cols or col in constant_cols:
            continue
        if col.lower() in priority_names:
            target_candidates.insert(0, col)
        elif df[col].dropna().nunique() == 2:
            target_candidates.append(col)
    # Also include low-cardinality multiclass or continuous targets if nothing binary
    for col in df.columns:
        if col in identifier_cols or col in constant_cols or col in target_candidates:
            continue
        nu = df[col].dropna().nunique()
        if 2 < nu <= 10:
            target_candidates.append(col)

    recommended_target = target_candidates[0] if target_candidates else None
    recommended_task = "anomaly_detection"
    class_imbalance_label = "N/A"

    if recommended_target is not None:
        t_series = df[recommended_target].dropna()
        nu = int(t_series.nunique())
        if nu == 2:
            recommended_task = "binary_classification"
            vc = t_series.value_counts()
            if vc.min() > 0:
                ratio = round(float(vc.max() / vc.min()), 2)
                class_imbalance_label = f"{ratio}:1"
        elif 2 < nu <= 15:
            recommended_task = "multiclass_classification"
        elif pd.api.types.is_numeric_dtype(t_series):
            recommended_task = "regression"

    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = round(float(duplicate_count / max(1, n_rows) * 100.0), 2)
    total_missing_cells = int(df.isna().sum().sum())
    overall_missing_pct = round(float(total_missing_cells / max(1, n_rows * max(1, n_cols)) * 100.0), 2)

    # Quality score (0-100)
    quality_penalty = (
        min(35.0, overall_missing_pct * 1.5)
        + min(20.0, duplicate_pct * 1.5)
        + min(20.0, len(constant_cols) * 5.0)
        + min(25.0, len(high_missing_cols) * 6.0)
    )
    quality_score = round(max(0.0, 100.0 - quality_penalty), 1)

    recommended_time_col = datetime_cols[0] if datetime_cols else ("step" if "step" in df.columns else None)

    return {
        "dataset_name": dataset_name,
        "rows": n_rows,
        "columns": n_cols,
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "identifier_columns": identifier_cols,
        "high_missing_columns": high_missing_cols,
        "constant_columns": constant_cols,
        "leakage_columns": leakage_cols,
        "target_candidates": target_candidates,
        "recommended_target": recommended_target,
        "recommended_task": recommended_task,
        "recommended_time_column": recommended_time_col,
        "missing_pct": overall_missing_pct,
        "total_missing_cells": total_missing_cells,
        "duplicate_count": duplicate_count,
        "duplicate_pct": duplicate_pct,
        "class_imbalance": class_imbalance_label,
        "quality_score": quality_score,
        "column_profiles": column_profiles,
    }


def check_schema_compatibility(
    df: pd.DataFrame,
    required_raw_columns: list[str],
) -> dict[str, Any]:
    """Verify whether an unlabeled dataset satisfies a trained model's raw feature schema."""
    present_cols = set(df.columns)
    required_set = list(required_raw_columns)
    missing_cols = [c for c in required_set if c not in present_cols]
    matched_cols = [c for c in required_set if c in present_cols]
    extra_cols = [c for c in df.columns if c not in set(required_set)]

    return {
        "is_compatible": len(missing_cols) == 0,
        "missing_columns": missing_cols,
        "matched_columns": matched_cols,
        "extra_columns": extra_cols,
        "message": (
            "Dataset schema satisfies all required model features."
            if not missing_cols
            else f"Incompatible schema: missing required columns ({', '.join(missing_cols)})."
        ),
    }
