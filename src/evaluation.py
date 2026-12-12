"""Model evaluation metrics, curves, and business-cost analysis for fraud detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    decision_threshold: float = 0.50,
    amounts: np.ndarray | pd.Series | None = None,
    review_cost_per_fp: float = 15.0,
) -> dict[str, Any]:
    """Compute held-out classification, ranking, and financial-cost metrics."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_arr >= decision_threshold).astype(int)

    precision = float(precision_score(y_true_arr, y_pred, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    report_dict = classification_report(
        y_true_arr,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate (0)", "Fraud (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_arr,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate (0)", "Fraud (1)"],
        zero_division=0,
    )

    if has_both_classes:
        pr_precisions, pr_recalls, pr_thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
        fpr, tpr, roc_thresholds = roc_curve(y_true_arr, y_prob_arr)
    else:
        pr_precisions, pr_recalls, pr_thresholds = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.5])
        fpr, tpr, roc_thresholds = np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.5])

    # Financial impact estimation
    if amounts is not None:
        amt_arr = np.nan_to_num(np.asarray(amounts, dtype=float), nan=0.0)
        fn_mask = (y_true_arr == 1) & (y_pred == 0)
        tp_mask = (y_true_arr == 1) & (y_pred == 1)
        missed_fraud_amount = float(amt_arr[fn_mask].sum())
        prevented_fraud_amount = float(amt_arr[tp_mask].sum())
    else:
        missed_fraud_amount = float(fn * 1000.0)
        prevented_fraud_amount = float(tp * 1000.0)

    fp_operational_cost = float(fp * review_cost_per_fp)
    total_estimated_cost = missed_fraud_amount + fp_operational_cost

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": float(decision_threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm,
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "pr_curve": {
            "precision": pr_precisions,
            "recall": pr_recalls,
            "thresholds": pr_thresholds,
        },
        "roc_curve": {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": roc_thresholds,
        },
        "missed_fraud_amount": missed_fraud_amount,
        "prevented_fraud_amount": prevented_fraud_amount,
        "fp_operational_cost": fp_operational_cost,
        "total_estimated_cost": total_estimated_cost,
    }
