"""Pydantic v2 API contracts for FinSight 2.0 REST endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class WorkspaceCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(default="", max_length=500)


class DatasetWizardConfigRequest(BaseModel):
    task_type: str = Field(..., pattern="^(binary_classification|multiclass_classification|regression|anomaly_detection)$")
    target_col: str | None = None
    identifier_cols: list[str] = Field(default_factory=list)
    excluded_cols: list[str] = Field(default_factory=list)
    datetime_cols: list[str] = Field(default_factory=list)
    split_mode: str = Field(default="chronological", pattern="^(chronological|stratified|random)$")
    time_col: str | None = None
    test_size: float = Field(default=0.20, ge=0.05, le=0.50)


class TrainExperimentRequest(BaseModel):
    workspace_id: str = "ws_default"
    dataset_id: str
    task_type: str = Field(default="binary_classification", pattern="^(binary_classification|multiclass_classification|regression|anomaly_detection)$")
    target_col: str | None = None
    identifier_cols: list[str] = Field(default_factory=list)
    excluded_cols: list[str] = Field(default_factory=list)
    datetime_cols: list[str] = Field(default_factory=list)
    split_mode: str = Field(default="chronological", pattern="^(chronological|stratified|random)$")
    time_col: str | None = None
    test_size: float = Field(default=0.20, ge=0.05, le=0.50)
    model_names: list[str] = Field(min_length=1)
    numeric_imputer: str = Field(default="median", pattern="^(median|mean)$")
    numeric_scaler: str = Field(default="standard", pattern="^(standard|robust|none)$")
    clip_outliers: bool = False
    categorical_encoder: str = Field(default="onehot", pattern="^(onehot|ordinal)$")
    feature_selection: str = Field(default="none", pattern="^(none|correlation|mutual_info|model_importance)$")
    max_features: int | None = Field(default=None, ge=2, le=200)
    apply_feature_engineering: bool = True
    use_smote: bool = False
    calibration_method: str = Field(default="none", pattern="^(none|platt|isotonic)$")
    tuning_mode: str = Field(default="none", pattern="^(none|random|grid)$")
    tuning_budget: int = Field(default=6, ge=2, le=15)
    run_cv: bool = True
    contamination: float = Field(default=0.02, ge=0.005, le=0.25)
    decision_threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    fp_cost: float = Field(default=15.0, ge=0.0)
    fn_cost: float = Field(default=500.0, ge=0.0)
    auto_register_best: bool = True


class SinglePredictionRequest(BaseModel):
    workspace_id: str = "ws_default"
    model_id: str | None = None
    transaction_ref: str | None = None
    features: dict[str, Any]
    low_threshold: float = Field(default=0.20, ge=0.01, le=0.90)
    high_threshold: float = Field(default=0.70, ge=0.05, le=0.99)


class ThresholdAnalysisRequest(BaseModel):
    model_id: str | None = None
    fp_cost: float = Field(default=15.0, ge=0.0)
    fn_cost: float = Field(default=500.0, ge=0.0)
    investigation_cost: float = Field(default=25.0, ge=0.0)
    low_threshold: float = Field(default=0.20, ge=0.01, le=0.80)
    risk_tolerance: float = Field(default=0.50, ge=0.0, le=1.0)


class InvestigationUpdateRequest(BaseModel):
    analyst_name: str = Field(default="Lead Risk Analyst", min_length=1, max_length=80)
    analyst_status: str = Field(..., pattern="^(OPEN|CONFIRMED_FRAUD|CONFIRMED_LEGIT|ESCALATED)$")
    analyst_action: str = Field(..., pattern="^(APPROVE|MANUAL REVIEW|DECLINE|ESCALATE|NONE)$")
    note: str = Field(default="", max_length=2000)
    actual_label: int | None = Field(default=None, ge=0, le=1)
