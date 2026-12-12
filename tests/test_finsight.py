"""Automated tests for FinSight ML pipeline, data validation, decision engine, and bulk scoring."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    DatasetValidationError,
    generate_demo_paysim_data,
    load_csv_file,
    suggest_excluded_columns,
    validate_dataset,
)
from src.decision_engine import apply_decision_thresholds
from src.explainability import compute_global_importance, explain_single_prediction
from src.model_training import (
    MODEL_LOGISTIC_REGRESSION,
    MODEL_RANDOM_FOREST,
    train_models,
)
from src.monitoring import compute_drift_report, compute_psi
from src.prediction import predict_bulk_transactions, predict_single_transaction


@pytest.fixture(scope="module")
def demo_df() -> pd.DataFrame:
    return generate_demo_paysim_data(n_rows=1500, fraud_rate=0.03, seed=42)


@pytest.fixture(scope="module")
def trained_artifacts(demo_df: pd.DataFrame):
    excluded = suggest_excluded_columns(demo_df, "isFraud")
    bundles, comparison_df, split = train_models(
        df=demo_df,
        target_col="isFraud",
        excluded_cols=excluded,
        model_names=[MODEL_LOGISTIC_REGRESSION, MODEL_RANDOM_FOREST],
        test_size=0.20,
        prefer_chronological=True,
        apply_feature_engineering=True,
        use_smote=False,
    )
    return bundles, comparison_df, split


def test_csv_loading_valid_and_invalid():
    valid_csv = io.BytesIO(
        b"step,type,amount,oldbalanceOrg,oldbalanceDest,isFraud\n"
        b"1,PAYMENT,120.5,5000.0,0.0,0\n"
        b"2,TRANSFER,9000.0,9000.0,0.0,1\n"
    )
    df = load_csv_file(valid_csv)
    assert len(df) == 2
    assert list(df.columns) == ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "isFraud"]

    # Empty CSV should raise DatasetValidationError
    empty_csv = io.BytesIO(b"")
    with pytest.raises(DatasetValidationError):
        load_csv_file(empty_csv)

    # Header-only CSV should raise DatasetValidationError
    header_only = io.BytesIO(b"step,type,amount,isFraud\n")
    with pytest.raises(DatasetValidationError):
        load_csv_file(header_only)


def test_invalid_dataset_validation():
    tiny_df = pd.DataFrame({"amount": [10.0, 20.0], "isFraud": [0, 1]})
    is_valid, errs, _ = validate_dataset(tiny_df, "isFraud")
    assert not is_valid
    assert any("at least 20 rows" in e for e in errs)

    non_binary = pd.DataFrame({"amount": range(30), "isFraud": [0, 1, 2] * 10})
    is_valid2, errs2, _ = validate_dataset(non_binary, "isFraud")
    assert not is_valid2
    assert any("binary" in e.lower() for e in errs2)


def test_leakage_exclusion_and_chronological_split(demo_df: pd.DataFrame, trained_artifacts):
    _, _, split = trained_artifacts
    assert "Chronological split" in split.split_strategy
    for leak_col in ("nameOrig", "nameDest", "newbalanceOrig", "newbalanceDest", "isFlaggedFraud"):
        assert leak_col not in split.feature_columns


def test_missing_values_and_unseen_categories_handling(demo_df: pd.DataFrame):
    df_dirty = demo_df.copy()
    # Inject missing values in numeric and categorical columns
    df_dirty.loc[df_dirty.index[:25], "amount"] = np.nan
    df_dirty.loc[df_dirty.index[25:45], "type"] = np.nan
    df_dirty.loc[df_dirty.index[45:60], "oldbalanceOrg"] = np.nan

    excluded = suggest_excluded_columns(df_dirty, "isFraud")
    bundles, _, _ = train_models(
        df=df_dirty,
        target_col="isFraud",
        excluded_cols=excluded,
        model_names=[MODEL_RANDOM_FOREST],
        use_smote=True,
    )
    rf_bundle = bundles[MODEL_RANDOM_FOREST]

    # Bulk predict with missing values AND an unseen transaction type ("CRYPTO_WIRE")
    unseen_batch = pd.DataFrame(
        [
            {"step": 500, "type": "CRYPTO_WIRE", "amount": np.nan, "oldbalanceOrg": 50000.0, "oldbalanceDest": 0.0},
            {"step": 501, "type": "TRANSFER", "amount": 250000.0, "oldbalanceOrg": 250000.0, "oldbalanceDest": np.nan},
        ]
    )
    scored = predict_bulk_transactions(rf_bundle, unseen_batch, low_threshold=0.20, high_threshold=0.70)
    assert len(scored) == 2
    assert scored["fraud_probability"].between(0.0, 1.0).all()
    assert set(scored["risk_level"]).issubset({"LOW", "MEDIUM", "HIGH"})


def test_single_predictions_legit_vs_suspicious(trained_artifacts):
    bundles, comp_df, _ = trained_artifacts
    assert not comp_df.empty
    rf_bundle = bundles[MODEL_RANDOM_FOREST]

    legit_tx = {
        "step": 120,
        "type": "PAYMENT",
        "amount": 150.0,
        "oldbalanceOrg": 45000.0,
        "oldbalanceDest": 0.0,
    }
    suspicious_tx = {
        "step": 620,
        "type": "TRANSFER",
        "amount": 480000.0,
        "oldbalanceOrg": 480000.0,
        "oldbalanceDest": 0.0,
    }

    legit_res = predict_single_transaction(rf_bundle, legit_tx)
    susp_res = predict_single_transaction(rf_bundle, suspicious_tx)

    assert 0.0 <= legit_res["fraud_probability"] <= 1.0
    assert 0.0 <= susp_res["fraud_probability"] <= 1.0
    assert susp_res["fraud_probability"] > legit_res["fraud_probability"]


def test_decision_threshold_logic():
    low = apply_decision_thresholds(0.10, transaction_amount=1000.0, low_threshold=0.20, high_threshold=0.70)
    assert low["risk_level"] == "LOW"
    assert low["recommended_action"] == "APPROVE"
    assert low["estimated_exposure"] == 100.0

    med = apply_decision_thresholds(0.45, transaction_amount=2000.0, low_threshold=0.20, high_threshold=0.70)
    assert med["risk_level"] == "MEDIUM"
    assert med["recommended_action"] == "MANUAL REVIEW"
    assert med["estimated_exposure"] == 900.0

    high = apply_decision_thresholds(0.85, transaction_amount=10000.0, low_threshold=0.20, high_threshold=0.70)
    assert high["risk_level"] == "HIGH"
    assert high["recommended_action"] == "DECLINE"
    assert high["estimated_exposure"] == 8500.0

    with pytest.raises(ValueError):
        apply_decision_thresholds(0.5, low_threshold=0.8, high_threshold=0.4)


def test_explainability_global_and_local(trained_artifacts):
    bundles, _, _ = trained_artifacts
    rf_bundle = bundles[MODEL_RANDOM_FOREST]

    global_imp = compute_global_importance(rf_bundle, max_samples=60)
    assert not global_imp["importance_df"].empty
    assert len(global_imp["importance_df"]) == len(rf_bundle.feature_names_out)

    pred = predict_single_transaction(
        rf_bundle,
        {"step": 500, "type": "TRANSFER", "amount": 320000.0, "oldbalanceOrg": 320000.0, "oldbalanceDest": 0.0},
    )
    local_expl = explain_single_prediction(rf_bundle, pred["transformed_row"], top_k=5)
    assert not local_expl["contributions_df"].empty
    assert len(local_expl["human_reasons"]) >= 1


def test_monitoring_drift_calculations(demo_df: pd.DataFrame):
    shifted_df = demo_df.copy()
    shifted_df["amount"] = shifted_df["amount"] * 4.5
    drift = compute_drift_report(demo_df, shifted_df, numeric_cols=["amount", "oldbalanceOrg"])
    assert not drift.empty
    amt_row = drift[drift["Feature"] == "amount"].iloc[0]
    assert amt_row["PSI"] > 0.1
    assert compute_psi(demo_df["amount"].to_numpy(), demo_df["amount"].to_numpy()) == 0.0
