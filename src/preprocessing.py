"""Leakage-free preprocessing, target normalization, and chronological/stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import engineer_features


@dataclass
class PreparedSplit:
    """Container for leak-free train/test split data and metadata."""

    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    split_strategy: str
    test_metadata_df: pd.DataFrame


def normalize_binary_target(series: pd.Series) -> pd.Series:
    """Convert binary target column values into integer 0/1 labels."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        unique_vals = sorted(series.dropna().unique().tolist())
        if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            return series.astype(int)
        if len(unique_vals) == 2:
            mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
            return series.map(mapping).astype(int)
        raise ValueError(f"Target column must be binary; found values {unique_vals}.")

    normalized = series.astype(str).str.strip().str.lower()
    positive_tokens = {"1", "true", "yes", "fraud", "positive", "y"}
    negative_tokens = {"0", "false", "no", "legit", "legitimate", "negative", "n"}

    unique_str = set(normalized.dropna().unique())
    if unique_str.issubset(positive_tokens | negative_tokens) and len(unique_str) == 2:
        return normalized.map(lambda v: 1 if v in positive_tokens else 0).astype(int)

    unique_sorted = sorted(series.dropna().astype(str).unique().tolist())
    if len(unique_sorted) == 2:
        mapping = {unique_sorted[0]: 0, unique_sorted[1]: 1}
        return series.astype(str).map(mapping).astype(int)

    raise ValueError(f"Target column must contain exactly 2 classes; found {len(unique_sorted)}.")


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer safe against missing values and unseen categories."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No numeric or categorical feature columns available for preprocessing.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_train_test_data(
    df: pd.DataFrame,
    target_col: str,
    excluded_cols: list[str] | None = None,
    test_size: float = 0.20,
    prefer_chronological: bool = True,
    apply_feature_engineering: bool = True,
    random_state: int = 42,
) -> PreparedSplit:
    """Prepare features, normalize target, and perform chronological or stratified split."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    # Drop rows with missing target
    clean_df = df.dropna(subset=[target_col]).copy()
    y_all = normalize_binary_target(clean_df[target_col])

    excluded = set(excluded_cols or [])
    excluded.add(target_col)

    # Select raw input columns before feature engineering so excluded columns don't create engineered leaks
    raw_feature_cols = [c for c in clean_df.columns if c not in excluded]
    if not raw_feature_cols:
        raise ValueError("No feature columns remain after exclusions.")

    features_df = clean_df[raw_feature_cols].copy()
    if apply_feature_engineering:
        features_df = engineer_features(features_df)

    # Identify numeric & categorical columns
    numeric_cols = [
        c for c in features_df.columns if pd.api.types.is_numeric_dtype(features_df[c])
    ]
    categorical_cols = [
        c for c in features_df.columns if c not in numeric_cols
    ]

    # Standardize categorical columns as strings while preserving NaN for imputation
    for col in categorical_cols:
        features_df[col] = features_df[col].where(features_df[col].isna(), features_df[col].astype(str))

    split_strategy = "Stratified random split"
    use_chrono = (
        prefer_chronological
        and "step" in clean_df.columns
        and pd.api.types.is_numeric_dtype(clean_df["step"])
        and clean_df["step"].nunique(dropna=True) >= 5
    )

    if use_chrono:
        order_idx = clean_df["step"].fillna(0).sort_values(kind="mergesort").index
        n_total = len(order_idx)
        split_point = int(round(n_total * (1.0 - test_size)))
        split_point = max(1, min(n_total - 1, split_point))

        train_idx = order_idx[:split_point]
        test_idx = order_idx[split_point:]

        # Verify both splits contain both classes
        if y_all.loc[train_idx].nunique() == 2 and y_all.loc[test_idx].nunique() == 2:
            X_train = features_df.loc[train_idx].reset_index(drop=True)
            X_test = features_df.loc[test_idx].reset_index(drop=True)
            y_train = y_all.loc[train_idx].reset_index(drop=True)
            y_test = y_all.loc[test_idx].reset_index(drop=True)
            test_meta = clean_df.loc[test_idx].reset_index(drop=True)
            split_strategy = "Chronological split (ordered by step)"
        else:
            use_chrono = False

    if not use_chrono:
        train_idx, test_idx = train_test_split(
            clean_df.index,
            test_size=test_size,
            random_state=random_state,
            stratify=y_all,
        )
        X_train = features_df.loc[train_idx].reset_index(drop=True)
        X_test = features_df.loc[test_idx].reset_index(drop=True)
        y_train = y_all.loc[train_idx].reset_index(drop=True)
        y_test = y_all.loc[test_idx].reset_index(drop=True)
        test_meta = clean_df.loc[test_idx].reset_index(drop=True)
        split_strategy = "Stratified random split (chronological fallback when step lacks class coverage)"

    return PreparedSplit(
        X_train_raw=X_train,
        X_test_raw=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_columns=list(features_df.columns),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        split_strategy=split_strategy,
        test_metadata_df=test_meta,
    )


def prepare_inference_features(
    df: pd.DataFrame,
    raw_input_columns: list[str],
    expected_feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
    apply_feature_engineering: bool = True,
) -> pd.DataFrame:
    """Align inference input DataFrame to exact training feature schema safely."""
    working = df.copy()
    for col in raw_input_columns:
        if col not in working.columns:
            working[col] = np.nan

    working = working[raw_input_columns].copy()
    if apply_feature_engineering:
        working = engineer_features(working)

    for col in expected_feature_columns:
        if col not in working.columns:
            working[col] = np.nan

    working = working[expected_feature_columns].copy()

    for col in numeric_columns:
        if col in working.columns:
            working[col] = pd.to_numeric(working[col], errors="coerce")

    for col in categorical_columns:
        if col in working.columns:
            working[col] = working[col].where(working[col].isna(), working[col].astype(str))

    return working
