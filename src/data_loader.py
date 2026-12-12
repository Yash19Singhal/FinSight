"""Dataset loading, validation, inspection, and synthetic PaySim demo generation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_EXCLUDED_COLUMNS,
    LOCAL_PAYSIM_PATH,
    PAYSIM_COLUMNS,
    PAYSIM_TRANSACTION_TYPES,
)


class DatasetValidationError(ValueError):
    """Raised when an uploaded or loaded CSV dataset fails structural validation."""


def generate_demo_paysim_data(
    n_rows: int = 12000,
    fraud_rate: float = 0.018,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic PaySim-compatible transaction dataset.

    All fraud patterns are probabilistic rather than deterministic rules so ML models
    must learn risk gradients across amount, balance ratios, transaction type, and timing.
    """
    if n_rows < 50:
        raise ValueError("n_rows must be at least 50 to generate a meaningful demo dataset.")

    rng = np.random.default_rng(seed)

    # Chronological steps across ~31 days (1..744 hours)
    steps = np.sort(rng.integers(1, 745, size=n_rows))

    # Transaction types following PaySim proportions
    type_probs = [0.338, 0.083, 0.352, 0.007, 0.220]
    tx_types = rng.choice(PAYSIM_TRANSACTION_TYPES, size=n_rows, p=type_probs)

    # Base amounts by transaction type (log-normal distributions)
    amounts = np.zeros(n_rows, dtype=float)
    old_bal_orig = np.zeros(n_rows, dtype=float)
    old_bal_dest = np.zeros(n_rows, dtype=float)

    for i, tx_type in enumerate(tx_types):
        if tx_type == "PAYMENT":
            amounts[i] = np.round(np.exp(rng.normal(8.4, 0.9)), 2)
            old_bal_orig[i] = np.round(amounts[i] * rng.uniform(1.2, 8.0), 2)
            old_bal_dest[i] = 0.0  # Merchants in PaySim show 0 dest balance
        elif tx_type == "CASH_IN":
            amounts[i] = np.round(np.exp(rng.normal(11.3, 0.8)), 2)
            old_bal_orig[i] = np.round(rng.uniform(0, 350_000), 2)
            old_bal_dest[i] = np.round(rng.uniform(5_000, 900_000), 2)
        elif tx_type == "DEBIT":
            amounts[i] = np.round(np.exp(rng.normal(8.0, 0.9)), 2)
            old_bal_orig[i] = np.round(amounts[i] * rng.uniform(1.1, 6.0), 2)
            old_bal_dest[i] = np.round(rng.uniform(1_000, 200_000), 2)
        elif tx_type == "TRANSFER":
            amounts[i] = np.round(np.exp(rng.normal(11.8, 1.0)), 2)
            old_bal_orig[i] = np.round(
                rng.choice([0.0, rng.uniform(1_000, 500_000)], p=[0.20, 0.80]), 2
            )
            old_bal_dest[i] = np.round(rng.uniform(0, 600_000), 2)
        else:  # CASH_OUT
            amounts[i] = np.round(np.exp(rng.normal(11.4, 0.9)), 2)
            old_bal_orig[i] = np.round(
                rng.choice([0.0, rng.uniform(1_000, 400_000)], p=[0.25, 0.75]), 2
            )
            old_bal_dest[i] = np.round(rng.uniform(0, 500_000), 2)

    amounts = np.clip(amounts, 1.0, 10_000_000.0)

    # Inject fraud patterns strictly on TRANSFER and CASH_OUT with realistic overlap
    is_fraud = np.zeros(n_rows, dtype=int)
    eligible_idx = np.where(np.isin(tx_types, ["TRANSFER", "CASH_OUT"]))[0]
    n_fraud = max(10, min(len(eligible_idx) // 2, int(round(n_rows * fraud_rate))))
    fraud_idx = rng.choice(eligible_idx, size=n_fraud, replace=False)

    for idx in fraud_idx:
        is_fraud[idx] = 1
        # Fraudulent transactions tend to be larger, drain origin accounts, and often target empty/low dest accounts
        if rng.random() < 0.82:
            fraud_amt = np.round(np.exp(rng.normal(12.6, 0.95)), 2)
            fraud_amt = float(np.clip(fraud_amt, 5_000.0, 9_500_000.0))
            amounts[idx] = fraud_amt
            # Account drain pattern: oldbalanceOrg closely matches or slightly exceeds/falls short of amount
            if rng.random() < 0.78:
                old_bal_orig[idx] = np.round(fraud_amt * rng.uniform(0.95, 1.05), 2)
            else:
                old_bal_orig[idx] = np.round(fraud_amt * rng.uniform(0.50, 1.40), 2)
        if rng.random() < 0.65:
            old_bal_dest[idx] = np.round(rng.uniform(0.0, 2_500.0), 2)

    # Also add some legitimate high-value TRANSFER/CASH_OUT transactions to avoid trivial separation
    legit_eligible = np.setdiff1d(eligible_idx, fraud_idx)
    n_hard_neg = min(len(legit_eligible), n_fraud * 2)
    hard_neg_idx = rng.choice(legit_eligible, size=n_hard_neg, replace=False)
    for idx in hard_neg_idx:
        if rng.random() < 0.5:
            amounts[idx] = np.round(np.exp(rng.normal(12.3, 0.7)), 2)
            old_bal_orig[idx] = np.round(amounts[idx] * rng.uniform(1.02, 1.8), 2)

    # Compute post-transaction balances (excluded from training to avoid leakage)
    new_bal_orig = np.where(
        tx_types == "CASH_IN",
        np.round(old_bal_orig + amounts, 2),
        np.round(np.maximum(0.0, old_bal_orig - amounts), 2),
    )
    new_bal_dest = np.where(
        tx_types == "PAYMENT",
        0.0,
        np.where(
            tx_types == "CASH_OUT",
            old_bal_dest,
            np.round(old_bal_dest + amounts, 2),
        ),
    )

    # Synthetic anonymized identifiers
    orig_ids = np.array([f"C{rng.integers(100_000_000, 999_999_999)}" for _ in range(n_rows)])
    dest_ids = np.array(
        [
            f"M{rng.integers(100_000_000, 999_999_999)}"
            if t == "PAYMENT"
            else f"C{rng.integers(100_000_000, 999_999_999)}"
            for t in tx_types
        ]
    )

    # PaySim's legacy rule flag (transfers > 200k) - excluded from ML features
    is_flagged = ((tx_types == "TRANSFER") & (amounts > 200_000) & (is_fraud == 1) & (rng.random(n_rows) < 0.05)).astype(int)

    df = pd.DataFrame(
        {
            "step": steps,
            "type": tx_types,
            "amount": amounts,
            "nameOrig": orig_ids,
            "oldbalanceOrg": old_bal_orig,
            "newbalanceOrig": new_bal_orig,
            "nameDest": dest_ids,
            "oldbalanceDest": old_bal_dest,
            "newbalanceDest": new_bal_dest,
            "isFraud": is_fraud,
            "isFlaggedFraud": is_flagged,
        }
    )
    return df


def load_csv_file(source: Any, max_rows: int | None = None) -> pd.DataFrame:
    """Safely load a CSV file from a path, file-like object, or Streamlit UploadedFile."""
    if source is None:
        raise DatasetValidationError("No CSV file was provided.")

    try:
        if hasattr(source, "seek"):
            source.seek(0)
        read_kwargs: dict[str, Any] = {"low_memory": False}
        if max_rows is not None and max_rows > 0:
            read_kwargs["nrows"] = max_rows
        df = pd.read_csv(source, **read_kwargs)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The uploaded CSV file is empty or has no columns.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError(f"Malformed CSV format: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "Unable to decode file as UTF-8 CSV. Please export as a standard UTF-8 CSV."
        ) from exc
    except Exception as exc:
        raise DatasetValidationError(f"Failed to read CSV file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetValidationError("The CSV dataset contains zero rows or zero columns.")

    # Strip whitespace from column names
    df.columns = [str(col).strip() for col in df.columns]
    return df


def load_local_paysim_sample(
    csv_path: Path = LOCAL_PAYSIM_PATH,
    max_rows: int = 30000,
    seed: int = 42,
) -> pd.DataFrame:
    """Load a memory-bounded, chronologically ordered sample from the local PaySim CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Local PaySim file not found at {csv_path}")

    rng = np.random.default_rng(seed)
    fraud_chunks: list[pd.DataFrame] = []
    legit_chunks: list[pd.DataFrame] = []

    # Sample ~0.4% of non-fraud rows across chunks plus all/capped fraud rows to preserve time span
    chunk_iter = pd.read_csv(csv_path, chunksize=200_000, low_memory=False)
    for chunk in chunk_iter:
        if "isFraud" in chunk.columns:
            frauds = chunk[chunk["isFraud"] == 1]
            legits = chunk[chunk["isFraud"] == 0]
            if not frauds.empty:
                fraud_chunks.append(frauds)
            if not legits.empty:
                sample_frac = min(1.0, (max_rows * 0.9) / 6_350_000)
                legit_chunks.append(legits.sample(frac=sample_frac, random_state=seed))
        else:
            legit_chunks.append(chunk.sample(n=min(len(chunk), 1000), random_state=seed))

    fraud_df = pd.concat(fraud_chunks, ignore_index=True) if fraud_chunks else pd.DataFrame()
    legit_df = pd.concat(legit_chunks, ignore_index=True) if legit_chunks else pd.DataFrame()

    # Cap total size while maintaining a realistic imbalance (~2-3% or exact cap)
    if not fraud_df.empty:
        max_fraud = min(len(fraud_df), max(250, int(max_rows * 0.03)))
        if len(fraud_df) > max_fraud:
            fraud_df = fraud_df.sample(n=max_fraud, random_state=seed)
    target_legit = max(100, max_rows - len(fraud_df))
    if len(legit_df) > target_legit:
        legit_df = legit_df.sample(n=target_legit, random_state=int(rng.integers(1, 10000)))

    combined = pd.concat([fraud_df, legit_df], ignore_index=True)
    if "step" in combined.columns:
        combined = combined.sort_values("step").reset_index(drop=True)
    return combined


def is_paysim_schema(df: pd.DataFrame) -> bool:
    """Check whether a DataFrame matches core PaySim columns."""
    cols = set(df.columns)
    core = {"step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"}
    return core.issubset(cols)


def suggest_target_column(df: pd.DataFrame) -> str | None:
    """Infer a sensible default target column if present."""
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in ("isfraud", "fraud", "target", "label", "class", "is_fraud"):
        if candidate in lower_map:
            return lower_map[candidate]
    # Fallback: last binary column
    for col in reversed(df.columns):
        if df[col].dropna().nunique() == 2:
            return col
    return df.columns[-1] if len(df.columns) > 0 else None


def suggest_excluded_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Identify columns that should be excluded to avoid target leakage or identifier memorization."""
    excluded: list[str] = []
    n_rows = len(df)
    for col in df.columns:
        if col == target_col:
            continue
        low = col.lower()
        if low in DEFAULT_EXCLUDED_COLUMNS:
            excluded.append(col)
            continue
        # Heuristic checks for IDs or post-transaction leakage fields in custom CSVs
        if (
            low in {"id", "tx_id", "transaction_id", "account_id", "user_id", "customer_id"}
            or low.startswith("newbalance")
            or low.startswith("post_")
            or "flagged" in low
        ):
            excluded.append(col)
            continue
        if (pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object) and n_rows >= 50:
            nunique_ratio = df[col].nunique(dropna=True) / max(1, n_rows)
            if nunique_ratio > 0.85 and df[col].nunique(dropna=True) > 30:
                excluded.append(col)
    return excluded


def inspect_dataset(df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]:
    """Produce structural diagnostics for the Data Management module."""
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / max(1, len(df)) * 100).round(2)
    missing_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(df[c].dtype) for c in df.columns],
            "Missing Count": [int(missing_counts[c]) for c in df.columns],
            "Missing %": [float(missing_pct[c]) for c in df.columns],
            "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )

    class_distribution: dict[str, int] = {}
    imbalance_ratio: float | None = None
    fraud_rate_pct: float | None = None

    if target_col and target_col in df.columns:
        vc = df[target_col].value_counts(dropna=False)
        class_distribution = {str(k): int(v) for k, v in vc.items()}
        if len(vc) >= 2 and vc.min() > 0:
            imbalance_ratio = round(float(vc.max() / vc.min()), 2)
        if 1 in vc.index or "1" in vc.index:
            pos = vc.get(1, vc.get("1", 0))
            fraud_rate_pct = round(float(pos) / max(1, len(df)) * 100, 3)

    return {
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(missing_counts.sum()),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
        "is_paysim": is_paysim_schema(df),
        "schema_summary": missing_df,
        "class_distribution": class_distribution,
        "imbalance_ratio": imbalance_ratio,
        "fraud_rate_pct": fraud_rate_pct,
    }


def validate_dataset(
    df: pd.DataFrame,
    target_col: str,
    excluded_cols: list[str] | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Validate dataset readiness for ML training and evaluation."""
    errors: list[str] = []
    warnings: list[str] = []
    excluded = set(excluded_cols or [])

    if df is None or df.empty:
        errors.append("Dataset is empty.")
        return False, errors, warnings

    if len(df) < 20:
        errors.append(f"Dataset has only {len(df)} rows; at least 20 rows are required for train/test splitting.")

    if target_col not in df.columns:
        errors.append(f"Selected target column '{target_col}' does not exist in the dataset.")
        return False, errors, warnings

    target_series = df[target_col].dropna()
    if target_series.empty:
        errors.append(f"Target column '{target_col}' contains only missing values.")
    elif target_series.nunique() != 2:
        errors.append(
            f"Target column '{target_col}' must be binary (2 classes), found {target_series.nunique()} unique values."
        )
    else:
        min_class_count = int(target_series.value_counts().min())
        if min_class_count < 4:
            errors.append(
                f"Minority class in '{target_col}' has only {min_class_count} samples; at least 4 are required."
            )

    usable_features = [c for c in df.columns if c != target_col and c not in excluded]
    if not usable_features:
        errors.append("No usable feature columns remain after excluding the target and excluded columns.")

    if df.isna().sum().sum() > 0:
        warnings.append("Dataset contains missing values; median/most-frequent imputation will be applied during training.")

    if df.duplicated().sum() > 0:
        warnings.append(f"Dataset contains {int(df.duplicated().sum())} duplicate rows.")

    if is_paysim_schema(df):
        leaks_present = [c for c in ("newbalanceOrig", "newbalanceDest", "isFlaggedFraud") if c in usable_features]
        if leaks_present:
            warnings.append(
                f"Potential post-transaction/leakage fields included: {', '.join(leaks_present)}. "
                "Consider excluding them for realistic decision-time inference."
            )

    return len(errors) == 0, errors, warnings


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes for download."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")
