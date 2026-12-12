"""Backend unit, ML workbench, and FastAPI integration tests for FinSight 2.0."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as tc:
        yield tc


def test_health_and_bootstrap_overview(client: TestClient):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["version"] == "2.0.0"

    ov = client.get("/api/v1/overview?workspace_id=ws_default")
    assert ov.status_code == 200
    ov_data = ov.json()
    assert ov_data["kpis"]["transactions_analyzed"] >= 1000
    assert ov_data["active_model"] is not None
    assert len(ov_data["recent_suspicious_transactions"]) >= 1


def test_universal_csv_and_excel_upload_and_invalid_rejected(client: TestClient):
    # 1. Valid custom CSV upload (non-PaySim schema!)
    rng = np.random.default_rng(7)
    n = 90
    custom_df = pd.DataFrame(
        {
            "tx_id": [f"TX_{i}" for i in range(n)],
            "event_date": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
            "merchant_cat": rng.choice(["RETAIL", "WIRE", "TRAVEL"], size=n),
            "ticket_usd": np.round(rng.uniform(20, 5000, size=n), 2),
            "velocity_24h": rng.integers(1, 15, size=n),
            "chargeback": np.where(rng.random(n) < 0.25, 1, 0),
        }
    )
    csv_bytes = custom_df.to_csv(index=False).encode("utf-8")
    up_csv = client.post(
        "/api/v1/datasets/upload",
        data={"workspace_id": "ws_default"},
        files={"file": ("custom_cards.csv", csv_bytes, "text/csv")},
    )
    assert up_csv.status_code == 200
    ds_csv = up_csv.json()
    assert ds_csv["rows"] == n
    assert "tx_id" in ds_csv["schema_report"]["identifier_columns"]
    assert "event_date" in ds_csv["schema_report"]["datetime_columns"]

    # 2. Excel (.xlsx) upload
    xlsx_buf = io.BytesIO()
    custom_df.to_excel(xlsx_buf, index=False, engine="openpyxl")
    up_xlsx = client.post(
        "/api/v1/datasets/upload",
        data={"workspace_id": "ws_default"},
        files={"file": ("custom_cards.xlsx", xlsx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert up_xlsx.status_code == 200
    assert up_xlsx.json()["file_format"] == "xlsx"

    # 3. Invalid empty CSV rejected cleanly
    bad_up = client.post(
        "/api/v1/datasets/upload",
        data={"workspace_id": "ws_default"},
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert bad_up.status_code == 400


def test_multitask_workbench_regression_anomaly_and_calibration(client: TestClient):
    # Upload a dataset with missing values + numeric & categorical features
    rng = np.random.default_rng(19)
    n = 120
    df = pd.DataFrame(
        {
            "rec_id": [f"R{i}" for i in range(n)],
            "channel": rng.choice(["ACH", "CARD", "WIRE"], size=n),
            "spend": np.round(rng.uniform(10, 4000, size=n), 2),
            "risk_score_ext": np.where(rng.random(n) < 0.1, np.nan, np.round(rng.uniform(0, 100, size=n), 2)),
            "loss_estimate": np.round(rng.uniform(5, 800, size=n), 2),
            "is_fraud": np.array([0] * 90 + [1] * 30),
        }
    )
    up = client.post(
        "/api/v1/datasets/upload",
        data={"workspace_id": "ws_default"},
        files={"file": ("multi_task.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    ds_id = up.json()["id"]

    # Save wizard config
    wiz = client.put(
        f"/api/v1/datasets/{ds_id}/wizard",
        json={
            "task_type": "binary_classification",
            "target_col": "is_fraud",
            "identifier_cols": ["rec_id"],
            "excluded_cols": ["loss_estimate"],
            "datetime_cols": [],
            "split_mode": "stratified",
            "test_size": 0.2,
        },
    )
    assert wiz.status_code == 200

    # Train Binary Classification with Platt Calibration & Tuning
    train_bin = client.post(
        "/api/v1/workbench/train",
        json={
            "workspace_id": "ws_default",
            "dataset_id": ds_id,
            "task_type": "binary_classification",
            "target_col": "is_fraud",
            "identifier_cols": ["rec_id"],
            "excluded_cols": ["loss_estimate"],
            "split_mode": "stratified",
            "model_names": ["Logistic Regression"],
            "calibration_method": "platt",
            "tuning_mode": "random",
            "tuning_budget": 3,
            "auto_register_best": True,
        },
    )
    assert train_bin.status_code == 200
    bin_data = train_bin.json()
    assert bin_data["experiments"][0]["calibration_summary"]["method"] == "platt"
    assert "brier_after" in bin_data["experiments"][0]["calibration_summary"]
    custom_model_id = bin_data["registered_model"]["id"]

    # Train Regression
    train_reg = client.post(
        "/api/v1/workbench/train",
        json={
            "workspace_id": "ws_default",
            "dataset_id": ds_id,
            "task_type": "regression",
            "target_col": "loss_estimate",
            "identifier_cols": ["rec_id"],
            "excluded_cols": ["is_fraud"],
            "split_mode": "random",
            "model_names": ["Linear Regression"],
            "auto_register_best": False,
        },
    )
    assert train_reg.status_code == 200
    assert "rmse" in train_reg.json()["experiments"][0]["metrics"]

    # Train Anomaly Detection
    train_anom = client.post(
        "/api/v1/workbench/train",
        json={
            "workspace_id": "ws_default",
            "dataset_id": ds_id,
            "task_type": "anomaly_detection",
            "target_col": "is_fraud",
            "identifier_cols": ["rec_id"],
            "excluded_cols": ["loss_estimate"],
            "split_mode": "random",
            "model_names": ["Isolation Forest"],
            "auto_register_best": False,
        },
    )
    assert train_anom.status_code == 200
    assert "anomaly_count" in train_anom.json()["experiments"][0]["metrics"]

    # Unlabeled bulk scoring: incompatible schema MUST be rejected with 400
    bad_bulk = pd.DataFrame({"wrong_col_a": [1, 2], "wrong_col_b": [3, 4]}).to_csv(index=False).encode("utf-8")
    bulk_fail = client.post(
        "/api/v1/predictions/bulk",
        data={"workspace_id": "ws_default", "model_id": custom_model_id},
        files={"file": ("wrong.csv", bad_bulk, "text/csv")},
    )
    assert bulk_fail.status_code == 400
    assert "missing required columns" in bulk_fail.json()["detail"].lower()

    # Unlabeled bulk scoring: compatible schema succeeds
    good_bulk = pd.DataFrame(
        {"channel": ["WIRE", "UNKNOWN_RAIL"], "spend": [2500.0, 55.0], "risk_score_ext": [85.0, np.nan]}
    ).to_csv(index=False).encode("utf-8")
    bulk_ok = client.post(
        "/api/v1/predictions/bulk",
        data={"workspace_id": "ws_default", "model_id": custom_model_id},
        files={"file": ("good.csv", good_bulk, "text/csv")},
    )
    assert bulk_ok.status_code == 200
    assert bulk_ok.json()["rows_scored"] == 2


def test_single_prediction_threshold_explainability_registry_and_investigation(client: TestClient):
    # Ensure v1 PaySim model exists and roll back to it if custom model became active
    models = client.get("/api/v1/models?workspace_id=ws_default").json()
    assert len(models) >= 1
    v1 = next(m for m in models if m["version"] == "v1")
    act_res = client.post(f"/api/v1/models/{v1['id']}/activate")
    assert act_res.status_code == 200
    assert act_res.json()["status"] == "active"

    # Single prediction
    pred_res = client.post(
        "/api/v1/predictions/single",
        json={
            "workspace_id": "ws_default",
            "model_id": v1["id"],
            "features": {
                "step": 410,
                "type": "TRANSFER",
                "amount": 325000.0,
                "oldbalanceOrg": 325000.0,
                "oldbalanceDest": 0.0,
            },
            "low_threshold": 0.20,
            "high_threshold": 0.70,
        },
    )
    assert pred_res.status_code == 200
    pred_body = pred_res.json()
    assert 0.0 <= pred_body["raw_prediction"] <= 1.0
    pred_id = pred_body["prediction_id"]

    # Threshold curve optimization
    th_res = client.post(
        "/api/v1/decisions/threshold-analysis?workspace_id=ws_default",
        json={"model_id": v1["id"], "fp_cost": 15.0, "fn_cost": 500.0, "investigation_cost": 25.0},
    )
    assert th_res.status_code == 200
    assert len(th_res.json()["curve"]) >= 5
    assert 0.10 <= th_res.json()["recommended_threshold"] <= 0.95

    # Explainability endpoint
    exp_res = client.get(f"/api/v1/explainability?workspace_id=ws_default&model_id={v1['id']}&prediction_id={pred_id}")
    assert exp_res.status_code == 200
    assert len(exp_res.json()["global_importance"]) >= 3
    assert len(exp_res.json()["local_contributions"]) >= 3

    # Investigation update + audit trail
    inv_upd = client.patch(
        f"/api/v1/investigations/{pred_id}",
        json={
            "analyst_name": "Yash Singhal",
            "analyst_status": "CONFIRMED_FRAUD",
            "analyst_action": "DECLINE",
            "note": "Account fully drained into zero-balance destination.",
        },
    )
    assert inv_upd.status_code == 200
    assert inv_upd.json()["analyst_status"] == "CONFIRMED_FRAUD"
    assert len(inv_upd.json()["notes"]) == 1

    # Monitoring & Audit logs
    mon = client.get("/api/v1/monitoring?workspace_id=ws_default").json()
    assert mon["prediction_count"] >= 1
    assert "drift" in mon

    aud = client.get("/api/v1/audit-logs?workspace_id=ws_default").json()
    assert aud["total"] >= 1
