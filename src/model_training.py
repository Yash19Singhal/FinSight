"""Model training, imbalance handling, and model comparison for FinSight."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.evaluation import evaluate_predictions
from src.preprocessing import PreparedSplit, build_preprocessor, prepare_train_test_data

try:
    from imblearn.over_sampling import SMOTE

    SMOTE_AVAILABLE = True
except Exception:
    SMOTE_AVAILABLE = False

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


MODEL_LOGISTIC_REGRESSION = "Logistic Regression"
MODEL_RANDOM_FOREST = "Random Forest"
MODEL_XGBOOST = "XGBoost"


def get_available_model_names() -> list[str]:
    """Return list of supported classification models in this runtime."""
    models = [MODEL_LOGISTIC_REGRESSION, MODEL_RANDOM_FOREST]
    if XGBOOST_AVAILABLE:
        models.append(MODEL_XGBOOST)
    return models


@dataclass
class TrainedModelBundle:
    """Complete trained model artifact with preprocessor, schema, and held-out metrics."""

    model_name: str
    estimator: Any
    preprocessor: Any
    feature_names_out: list[str]
    raw_input_columns: list[str]
    expected_feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    target_col: str
    excluded_cols: list[str]
    apply_feature_engineering: bool
    use_smote: bool
    split_strategy: str
    training_time_sec: float
    train_size: int
    test_size: int
    train_fraud_count: int
    test_fraud_count: int
    metrics: dict[str, Any]
    X_train_sample: np.ndarray
    X_test_transformed: np.ndarray
    y_test: np.ndarray
    y_test_prob: np.ndarray
    test_metadata_df: pd.DataFrame
    is_synthetic_demo: bool = True
    dataset_label: str = "Synthetic PaySim Demo Dataset"


def _clean_feature_names(raw_names: list[str]) -> list[str]:
    """Strip scikit-learn transformer prefixes (num__/cat__) for cleaner UI display."""
    cleaned: list[str] = []
    for name in raw_names:
        if "__" in name:
            cleaned.append(name.split("__", 1)[1])
        else:
            cleaned.append(name)
    return cleaned


def _build_estimator(
    model_name: str,
    y_train: np.ndarray,
    use_smote: bool,
    random_state: int = 42,
) -> Any:
    """Instantiate configured classification estimator with class imbalance handling."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    pos_weight = float(n_neg / max(1, n_pos)) if not use_smote else 1.0

    if model_name == MODEL_LOGISTIC_REGRESSION:
        return LogisticRegression(
            max_iter=1000,
            class_weight=None if use_smote else "balanced",
            random_state=random_state,
        )
    if model_name == MODEL_RANDOM_FOREST:
        return RandomForestClassifier(
            n_estimators=160,
            max_depth=12,
            min_samples_leaf=4,
            class_weight=None if use_smote else "balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == MODEL_XGBOOST:
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("XGBoost is not installed in the current environment.")
        return XGBClassifier(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def train_models(
    df: pd.DataFrame,
    target_col: str,
    excluded_cols: list[str] | None = None,
    model_names: list[str] | None = None,
    test_size: float = 0.20,
    prefer_chronological: bool = True,
    apply_feature_engineering: bool = True,
    use_smote: bool = False,
    decision_threshold: float = 0.50,
    review_cost_per_fp: float = 15.0,
    is_synthetic_demo: bool = True,
    dataset_label: str = "Synthetic PaySim Demo Dataset",
    random_state: int = 42,
) -> tuple[dict[str, TrainedModelBundle], pd.DataFrame, PreparedSplit]:
    """Train requested fraud detection models on a leak-free split and compare metrics."""
    if model_names is None:
        model_names = get_available_model_names()

    excluded = list(excluded_cols or [])
    raw_input_cols = [c for c in df.columns if c != target_col and c not in set(excluded)]

    split: PreparedSplit = prepare_train_test_data(
        df=df,
        target_col=target_col,
        excluded_cols=excluded,
        test_size=test_size,
        prefer_chronological=prefer_chronological,
        apply_feature_engineering=apply_feature_engineering,
        random_state=random_state,
    )

    # Fit preprocessor ONLY on training features
    preprocessor = build_preprocessor(split.numeric_columns, split.categorical_columns)
    X_train_mat = preprocessor.fit_transform(split.X_train_raw)
    X_test_mat = preprocessor.transform(split.X_test_raw)

    y_train_arr = split.y_train.to_numpy().astype(int)
    y_test_arr = split.y_test.to_numpy().astype(int)

    # Apply SMOTE strictly to training matrix when requested and feasible
    applied_smote = False
    X_fit = X_train_mat
    y_fit = y_train_arr
    if use_smote and SMOTE_AVAILABLE:
        minority_count = int(min((y_train_arr == 0).sum(), (y_train_arr == 1).sum()))
        if minority_count >= 2:
            k_neighbors = min(5, minority_count - 1)
            smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
            X_fit, y_fit = smote.fit_resample(X_train_mat, y_train_arr)
            applied_smote = True

    feature_names_out = _clean_feature_names(list(preprocessor.get_feature_names_out()))
    amounts_test = (
        split.test_metadata_df["amount"] if "amount" in split.test_metadata_df.columns else None
    )

    # Compact representative training sample for SHAP background
    rng = np.random.default_rng(random_state)
    bg_size = min(150, len(X_train_mat))
    bg_idx = rng.choice(len(X_train_mat), size=bg_size, replace=False)
    X_train_sample = X_train_mat[bg_idx]

    bundles: dict[str, TrainedModelBundle] = {}
    comparison_rows: list[dict[str, Any]] = []

    for name in model_names:
        t0 = time.perf_counter()
        estimator = _build_estimator(name, y_fit, use_smote=applied_smote, random_state=random_state)
        estimator.fit(X_fit, y_fit)
        elapsed = round(time.perf_counter() - t0, 3)

        y_prob = np.clip(estimator.predict_proba(X_test_mat)[:, 1], 0.0, 1.0)
        metrics = evaluate_predictions(
            y_true=y_test_arr,
            y_prob=y_prob,
            decision_threshold=decision_threshold,
            amounts=amounts_test,
            review_cost_per_fp=review_cost_per_fp,
        )

        bundle = TrainedModelBundle(
            model_name=name,
            estimator=estimator,
            preprocessor=preprocessor,
            feature_names_out=feature_names_out,
            raw_input_columns=raw_input_cols,
            expected_feature_columns=split.feature_columns,
            numeric_columns=split.numeric_columns,
            categorical_columns=split.categorical_columns,
            target_col=target_col,
            excluded_cols=excluded,
            apply_feature_engineering=apply_feature_engineering,
            use_smote=applied_smote,
            split_strategy=split.split_strategy,
            training_time_sec=elapsed,
            train_size=int(len(y_train_arr)),
            test_size=int(len(y_test_arr)),
            train_fraud_count=int((y_train_arr == 1).sum()),
            test_fraud_count=int((y_test_arr == 1).sum()),
            metrics=metrics,
            X_train_sample=X_train_sample,
            X_test_transformed=X_test_mat,
            y_test=y_test_arr,
            y_test_prob=y_prob,
            test_metadata_df=split.test_metadata_df,
            is_synthetic_demo=is_synthetic_demo,
            dataset_label=dataset_label,
        )
        bundles[name] = bundle

        comparison_rows.append(
            {
                "Model": name,
                "PR-AUC": round(metrics["pr_auc"], 4),
                "ROC-AUC": round(metrics["roc_auc"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-Score": round(metrics["f1_score"], 4),
                "Est. Business Cost ($)": round(metrics["total_estimated_cost"], 2),
                "False Positives": metrics["fp"],
                "False Negatives": metrics["fn"],
                "Train Time (s)": elapsed,
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    return bundles, comparison_df, split
