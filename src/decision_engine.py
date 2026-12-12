"""Business Decision Engine converting fraud probabilities into risk levels and operational actions."""

from __future__ import annotations

from typing import Any

from src.config import (
    ACTION_APPROVE,
    ACTION_DECLINE,
    ACTION_REVIEW,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
)

THRESHOLD_CALIBRATION_NOTE = (
    "Policy Calibration Notice: The default thresholds (20% for Manual Review, 70% for Decline) "
    "are illustrative starting points, not universally valid fraud policies. Production thresholds "
    "should be calibrated against validation Precision-Recall curves, manual review team capacity, "
    "customer false-positive friction costs, and expected fraud loss."
)


def validate_thresholds(low_threshold: float, high_threshold: float) -> tuple[float, float]:
    """Validate and normalize low/high decision thresholds."""
    low = float(low_threshold)
    high = float(high_threshold)
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0.0 <= low_threshold < high_threshold <= 1.0 (got low={low}, high={high})."
        )
    return low, high


def apply_decision_thresholds(
    fraud_probability: float,
    transaction_amount: float = 0.0,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
    contributing_factors: list[str] | None = None,
) -> dict[str, Any]:
    """Map model probability and transaction amount into a business risk decision."""
    low, high = validate_thresholds(low_threshold, high_threshold)
    prob = min(1.0, max(0.0, float(fraud_probability)))
    amt = max(0.0, float(transaction_amount))

    if prob < low:
        risk_level = RISK_LOW
        recommended_action = ACTION_APPROVE
        band_desc = f"below the {low * 100:.0f}% low-risk threshold"
    elif prob < high:
        risk_level = RISK_MEDIUM
        recommended_action = ACTION_REVIEW
        band_desc = f"between {low * 100:.0f}% and {high * 100:.0f}% review thresholds"
    else:
        risk_level = RISK_HIGH
        recommended_action = ACTION_DECLINE
        band_desc = f"at or above the {high * 100:.0f}% high-risk threshold"

    estimated_exposure = round(prob * amt, 2)

    factor_summary = ""
    if contributing_factors:
        factor_summary = " Key model drivers: " + "; ".join(contributing_factors[:3]) + "."

    explanation = (
        f"Predicted fraud probability is {prob * 100:.1f}%, which falls {band_desc}. "
        f"Recommended action is {recommended_action} with an expected risk-weighted exposure of "
        f"${estimated_exposure:,.2f} on a ${amt:,.2f} transaction.{factor_summary}"
    )

    return {
        "fraud_probability": prob,
        "fraud_probability_pct": round(prob * 100.0, 2),
        "risk_level": risk_level,
        "recommended_action": recommended_action,
        "estimated_exposure": estimated_exposure,
        "explanation": explanation,
        "low_threshold": low,
        "high_threshold": high,
    }
