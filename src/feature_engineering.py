"""Decision-time feature engineering with zero target or post-transaction leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd


ENGINEERED_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "log_amount": "Log-transformed transaction amount (log1p) to stabilize skewed monetary values.",
    "amount_to_orig_balance_ratio": "Ratio of transaction amount to pre-transaction origin balance.",
    "orig_balance_remaining_est": "Estimated origin balance remaining (oldbalanceOrg - amount) prior to settlement.",
    "exceeds_orig_balance": "Indicator (1/0) whether transaction amount exceeds pre-transaction origin balance.",
    "exact_drain_flag": "Indicator (1/0) whether transaction drains almost the entire positive origin balance.",
    "orig_zero_balance_flag": "Indicator (1/0) whether origin account starts with zero balance.",
    "dest_zero_balance_flag": "Indicator (1/0) whether destination account starts with zero balance.",
    "orig_to_dest_balance_ratio": "Relative scale of pre-transaction origin vs. destination balances.",
    "hour_of_day": "Cyclical hour of day derived from step (step % 24).",
    "day_index": "Elapsed simulation day derived from step (step // 24).",
    "is_high_risk_type": "Indicator (1/0) for transfer or cash-out transaction types.",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create decision-time features from available transaction attributes.

    All computations operate strictly per-row on pre-transaction / request-time inputs
    so training, held-out evaluation, single inference, and bulk inference behave identically
    with zero target or future leakage.
    """
    out = df.copy()

    # Ensure numeric coercion safely for core numeric columns if present
    for num_col in ("amount", "oldbalanceOrg", "oldbalanceDest", "step"):
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    if "amount" in out.columns:
        amt = out["amount"].fillna(0.0).clip(lower=0.0)
        out["log_amount"] = np.log1p(amt)

    if "amount" in out.columns and "oldbalanceOrg" in out.columns:
        amt = out["amount"].fillna(0.0).clip(lower=0.0)
        orig = out["oldbalanceOrg"].fillna(0.0).clip(lower=0.0)

        out["amount_to_orig_balance_ratio"] = np.where(
            orig > 0,
            np.minimum(amt / (orig + 1.0), 1000.0),
            np.where(amt > 0, 1000.0, 0.0),
        )
        out["orig_balance_remaining_est"] = orig - amt
        out["exceeds_orig_balance"] = (amt > orig).astype(int)
        out["exact_drain_flag"] = ((orig > 0) & (np.abs(orig - amt) <= np.maximum(1.0, orig * 0.02))).astype(int)
        out["orig_zero_balance_flag"] = (orig <= 0.0).astype(int)

    if "oldbalanceDest" in out.columns:
        dest = out["oldbalanceDest"].fillna(0.0).clip(lower=0.0)
        out["dest_zero_balance_flag"] = (dest <= 0.0).astype(int)

    if "oldbalanceOrg" in out.columns and "oldbalanceDest" in out.columns:
        orig = out["oldbalanceOrg"].fillna(0.0).clip(lower=0.0)
        dest = out["oldbalanceDest"].fillna(0.0).clip(lower=0.0)
        out["orig_to_dest_balance_ratio"] = np.minimum((orig + 1.0) / (dest + 1.0), 10_000.0)

    if "step" in out.columns:
        step = out["step"].fillna(0).astype(float)
        out["hour_of_day"] = (step % 24).astype(int)
        out["day_index"] = (step // 24).astype(int)

    if "type" in out.columns:
        tx_type = out["type"].astype(str).str.upper().str.strip()
        out["is_high_risk_type"] = tx_type.isin(["TRANSFER", "CASH_OUT"]).astype(int)

    return out
