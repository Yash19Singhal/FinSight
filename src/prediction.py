"""Single and bulk transaction prediction inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.decision_engine import apply_decision_thresholds
from src.model_training import TrainedModelBundle
from src.preprocessing import prepare_inference_features


def predict_single_transaction(
    bundle: TrainedModelBundle,
    transaction_data: dict[str, Any],
) -> dict[str, Any]:
    """Run actual trained model inference for a single transaction input."""
    row_df = pd.DataFrame([transaction_data])
    aligned_df = prepare_inference_features(
        df=row_df,
        raw_input_columns=bundle.raw_input_columns,
        expected_feature_columns=bundle.expected_feature_columns,
        numeric_columns=bundle.numeric_columns,
        categorical_columns=bundle.categorical_columns,
        apply_feature_engineering=bundle.apply_feature_engineering,
    )
    transformed = bundle.preprocessor.transform(aligned_df)
    prob = float(np.clip(bundle.estimator.predict_proba(transformed)[0, 1], 0.0, 1.0))

    return {
        "fraud_probability": prob,
        "transformed_row": transformed,
        "aligned_features_df": aligned_df,
    }


def predict_bulk_transactions(
    bundle: TrainedModelBundle,
    df: pd.DataFrame,
    low_threshold: float,
    high_threshold: float,
    classification_cutoff: float = 0.50,
) -> pd.DataFrame:
    """Predict fraud probabilities, risk categories, and business actions for a CSV batch."""
    if df is None or df.empty:
        raise ValueError("Bulk prediction input dataset is empty.")

    aligned_df = prepare_inference_features(
        df=df,
        raw_input_columns=bundle.raw_input_columns,
        expected_feature_columns=bundle.expected_feature_columns,
        numeric_columns=bundle.numeric_columns,
        categorical_columns=bundle.categorical_columns,
        apply_feature_engineering=bundle.apply_feature_engineering,
    )
    transformed = bundle.preprocessor.transform(aligned_df)
    probs = np.clip(bundle.estimator.predict_proba(transformed)[:, 1], 0.0, 1.0)

    result_df = df.copy()
    result_df["fraud_probability"] = np.round(probs, 4)
    result_df["fraud_probability_pct"] = np.round(probs * 100.0, 2)
    result_df["predicted_class"] = (probs >= classification_cutoff).astype(int)

    risk_levels: list[str] = []
    actions: list[str] = []
    exposures: list[float] = []

    amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0) if "amount" in df.columns else pd.Series(np.zeros(len(df)))

    for prob, amt in zip(probs, amounts):
        decision = apply_decision_thresholds(
            fraud_probability=float(prob),
            transaction_amount=float(amt),
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        )
        risk_levels.append(decision["risk_level"])
        actions.append(decision["recommended_action"])
        exposures.append(decision["estimated_exposure"])

    result_df["risk_level"] = risk_levels
    result_df["recommended_action"] = actions
    result_df["estimated_exposure"] = np.round(exposures, 2)
    return result_df
