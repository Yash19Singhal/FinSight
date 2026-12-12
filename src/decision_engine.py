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


def analyze_threshold_curve(
    y_true: list[int] | Any,
    y_prob: list[float] | Any,
    amounts: list[float] | Any | None = None,
    fp_cost: float = 15.0,
    fn_cost: float = 500.0,
    investigation_cost: float = 25.0,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    risk_tolerance: float = 0.5,
) -> dict[str, Any]:
    """Sweep decision thresholds (0.05..0.95) against validation probabilities & business costs.

    Returns threshold curve points, decision action counts (Approve/Review/Decline),
    and the cost-optimal operating decline threshold.
    """
    import numpy as np
    from sklearn.metrics import precision_score, recall_score

    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    amt_arr = np.asarray(amounts, dtype=float) if amounts is not None else np.full(len(yt), float(fn_cost))

    thresholds = np.round(np.arange(0.10, 0.96, 0.05), 2)
    curve: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None

    # Weight false-negative loss slightly higher when risk tolerance is low
    fn_risk_multiplier = max(0.5, 1.5 - float(np.clip(risk_tolerance, 0.0, 1.0)))

    for th in thresholds:
        if th <= low_threshold:
            continue
        approve_mask = yp < low_threshold
        review_mask = (yp >= low_threshold) & (yp < th)
        decline_mask = yp >= th

        # Fraud missed when approved -> full loss; when reviewed -> partial catch (35% escapes)
        missed_approve = float(amt_arr[(yt == 1) & approve_mask].sum())
        missed_review = float(amt_arr[(yt == 1) & review_mask].sum()) * 0.35
        fn_loss = (missed_approve + missed_review) * fn_risk_multiplier

        fp_decline = int(((yt == 0) & decline_mask).sum())
        fp_review = int(((yt == 0) & review_mask).sum())
        total_fp_cost = fp_decline * float(fp_cost) + fp_review * float(investigation_cost)
        total_cost = round(fn_loss + total_fp_cost, 2)

        pred_flag = (yp >= th).astype(int)
        prec = float(precision_score(yt, pred_flag, zero_division=0))
        rec = float(recall_score(yt, pred_flag, zero_division=0))

        row = {
            "threshold": float(th),
            "approve_count": int(approve_mask.sum()),
            "review_count": int(review_mask.sum()),
            "decline_count": int(decline_mask.sum()),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "expected_fraud_loss": round(fn_loss, 2),
            "operational_cost": round(total_fp_cost, 2),
            "total_cost": total_cost,
        }
        curve.append(row)
        if best_row is None or total_cost < best_row["total_cost"]:
            best_row = row

    return {
        "curve": curve,
        "recommended_threshold": best_row["threshold"] if best_row else DEFAULT_HIGH_THRESHOLD,
        "recommended_summary": best_row,
        "low_threshold": float(low_threshold),
        "calibration_note": THRESHOLD_CALIBRATION_NOTE,
    }
