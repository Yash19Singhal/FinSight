"""Explainable AI module using SHAP with an accurately labeled fallback."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.model_training import (
    MODEL_LOGISTIC_REGRESSION,
    TrainedModelBundle,
)

try:
    import shap

    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


FEATURE_READABLE_NAMES: dict[str, str] = {
    "amount": "Transaction Amount",
    "log_amount": "Log Transaction Amount",
    "oldbalanceOrg": "Origin Pre-Tx Balance",
    "oldbalanceDest": "Destination Pre-Tx Balance",
    "step": "Simulation Time Step",
    "hour_of_day": "Hour of Day",
    "day_index": "Day Index",
    "amount_to_orig_balance_ratio": "Amount / Origin Balance Ratio",
    "orig_balance_remaining_est": "Estimated Remaining Origin Balance",
    "exceeds_orig_balance": "Amount Exceeds Origin Balance",
    "exact_drain_flag": "Near-Full Account Drain Indicator",
    "orig_zero_balance_flag": "Zero Origin Balance Indicator",
    "dest_zero_balance_flag": "Zero Destination Balance Indicator",
    "orig_to_dest_balance_ratio": "Origin / Destination Balance Ratio",
    "is_high_risk_type": "High-Risk Channel (Transfer / Cash-Out)",
}


def format_feature_label(raw_name: str) -> str:
    """Convert internal encoded feature names into readable labels."""
    if raw_name in FEATURE_READABLE_NAMES:
        return FEATURE_READABLE_NAMES[raw_name]
    if raw_name.startswith("type_"):
        tx_type = raw_name.split("type_", 1)[1]
        return f"Transaction Type: {tx_type}"
    return raw_name.replace("_", " ").title()


def _extract_positive_class_shap(values: Any, expected_value: Any) -> tuple[np.ndarray, float | None]:
    """Normalize SHAP output shapes across LinearExplainer, TreeExplainer, and binary classifiers."""
    base_val: float | None = None
    if expected_value is not None:
        exp_arr = np.atleast_1d(np.asarray(expected_value, dtype=float))
        base_val = float(exp_arr[1] if len(exp_arr) > 1 else exp_arr[0])

    if isinstance(values, list):
        arr = np.asarray(values[1] if len(values) > 1 else values[0], dtype=float)
    else:
        arr = np.asarray(values, dtype=float)

    # Handle 3D output (n_samples, n_features, 2) from newer SHAP/sklearn RF
    if arr.ndim == 3:
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)

    return arr, base_val


def _unwrap_estimator(est: Any) -> Any:
    """Extract underlying base estimator if wrapped in CalibratedClassifierCV."""
    if hasattr(est, "calibrated_classifiers_") and est.calibrated_classifiers_:
        inner = getattr(est.calibrated_classifiers_[0], "estimator", None)
        if inner is not None:
            return inner
    return est


def _compute_shap_values(bundle: Any, X_matrix: np.ndarray) -> tuple[np.ndarray, float | None]:
    """Compute positive-class SHAP values using an appropriate SHAP explainer."""
    if not SHAP_AVAILABLE:
        raise RuntimeError("SHAP library is not available.")

    est = _unwrap_estimator(bundle.estimator)
    if bundle.model_name == MODEL_LOGISTIC_REGRESSION:
        explainer = shap.LinearExplainer(est, bundle.X_train_sample)
        raw_vals = explainer.shap_values(X_matrix)
        return _extract_positive_class_shap(raw_vals, getattr(explainer, "expected_value", None))

    # Tree-based models (Decision Tree, Random Forest, Gradient Boosting, XGBoost)
    explainer = shap.TreeExplainer(est)
    raw_vals = explainer.shap_values(X_matrix, check_additivity=False)
    return _extract_positive_class_shap(raw_vals, getattr(explainer, "expected_value", None))


def _intrinsic_global_importance(bundle: Any) -> np.ndarray:
    """Fallback global feature importance from model coefficients or tree importances."""
    est = _unwrap_estimator(bundle.estimator)
    if hasattr(est, "feature_importances_"):
        return np.asarray(est.feature_importances_, dtype=float)
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float)
        return np.abs(coef[0] if coef.ndim > 1 else coef)
    return np.ones(len(bundle.feature_names_out), dtype=float) / max(1, len(bundle.feature_names_out))


def compute_global_importance(bundle: TrainedModelBundle, max_samples: int = 200) -> dict[str, Any]:
    """Compute global feature importance using SHAP when available, else model-intrinsic fallback."""
    X_eval = bundle.X_test_transformed
    if len(X_eval) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_eval), size=max_samples, replace=False)
        X_eval = X_eval[idx]

    shap_matrix: np.ndarray | None = None
    is_shap = False
    method_label = "Model Intrinsic Feature Importance (Fallback — not SHAP)"

    try:
        shap_matrix, _ = _compute_shap_values(bundle, X_eval)
        importances = np.mean(np.abs(shap_matrix), axis=0)
        is_shap = True
        method_label = "SHAP Global Importance (Mean |SHAP Value|)"
    except Exception:
        importances = _intrinsic_global_importance(bundle)

    df = pd.DataFrame(
        {
            "FeatureKey": bundle.feature_names_out,
            "Feature": [format_feature_label(f) for f in bundle.feature_names_out],
            "Importance": np.round(importances, 5),
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    return {
        "is_shap": is_shap,
        "method_label": method_label,
        "importance_df": df,
        "shap_matrix": shap_matrix,
        "X_eval": X_eval,
    }


def explain_single_prediction(
    bundle: TrainedModelBundle,
    transformed_row: np.ndarray,
    top_k: int = 8,
) -> dict[str, Any]:
    """Explain an individual prediction's positive and negative risk drivers."""
    row_2d = np.atleast_2d(transformed_row)
    is_shap = False
    base_value: float | None = None
    method_label = "Transparent Local Feature Contribution Fallback (not SHAP)"

    try:
        shap_arr, base_value = _compute_shap_values(bundle, row_2d)
        contribs = shap_arr[0]
        is_shap = True
        method_label = "SHAP Local Feature Contributions"
    except Exception:
        est = _unwrap_estimator(bundle.estimator)
        if hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float)
            coef_1d = coef[0] if coef.ndim > 1 else coef
            contribs = coef_1d * row_2d[0]
        else:
            # Signed mean-deviation weighted by global tree importance (transparent fallback, never labeled SHAP)
            bg_mean = np.mean(bundle.X_train_sample, axis=0)
            imp = _intrinsic_global_importance(bundle)
            contribs = (row_2d[0] - bg_mean) * imp

    df = pd.DataFrame(
        {
            "FeatureKey": bundle.feature_names_out,
            "Feature": [format_feature_label(f) for f in bundle.feature_names_out],
            "Contribution": np.round(contribs, 5),
            "AbsContribution": np.round(np.abs(contribs), 5),
        }
    )
    df["Direction"] = np.where(df["Contribution"] >= 0, "Increases Risk", "Reduces Risk")
    df = df.sort_values("AbsContribution", ascending=False).reset_index(drop=True)

    increasing_df = df[df["Contribution"] > 0].head(top_k)
    decreasing_df = df[df["Contribution"] < 0].head(top_k)

    human_reasons: list[str] = []
    for _, row in increasing_df.head(4).iterrows():
        human_reasons.append(
            f"{row['Feature']} increased risk score (impact +{row['Contribution']:.3f})"
        )
    if not human_reasons:
        for _, row in decreasing_df.head(3).iterrows():
            human_reasons.append(
                f"{row['Feature']} reduced risk score (impact {row['Contribution']:.3f})"
            )

    return {
        "is_shap": is_shap,
        "method_label": method_label,
        "base_value": base_value,
        "contributions_df": df,
        "top_contributions_df": df.head(top_k),
        "increasing_factors": increasing_df.to_dict(orient="records"),
        "decreasing_factors": decreasing_df.to_dict(orient="records"),
        "human_reasons": human_reasons,
    }
