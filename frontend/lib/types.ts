export interface Workspace {
  id: string;
  name: string;
  description: string;
  created_at?: string;
}

export interface ColumnProfile {
  name: string;
  raw_dtype: string;
  inferred_type: "numerical" | "categorical" | "datetime";
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  unique_ratio: number;
  is_identifier: boolean;
  is_constant: boolean;
  is_high_missing: boolean;
  is_potential_leakage: boolean;
  sample_values: string[];
}

export interface SchemaReport {
  dataset_name: string;
  rows: number;
  columns: number;
  numerical_columns: string[];
  categorical_columns: string[];
  datetime_columns: string[];
  identifier_columns: string[];
  high_missing_columns: string[];
  constant_columns: string[];
  leakage_columns: string[];
  target_candidates: string[];
  recommended_target: string | null;
  recommended_task: "binary_classification" | "multiclass_classification" | "regression" | "anomaly_detection";
  recommended_time_column: string | null;
  missing_pct: number;
  total_missing_cells: number;
  duplicate_count: number;
  duplicate_pct: number;
  class_imbalance: string;
  quality_score: number;
  column_profiles: ColumnProfile[];
}

export interface WizardConfig {
  task_type: "binary_classification" | "multiclass_classification" | "regression" | "anomaly_detection";
  target_col: string | null;
  identifier_cols: string[];
  excluded_cols: string[];
  datetime_cols: string[];
  split_mode: "chronological" | "stratified" | "random";
  time_col: string | null;
  test_size: number;
}

export interface DatasetRecord {
  id: string;
  workspace_id: string;
  name: string;
  file_format: string;
  file_size_bytes: number;
  rows: number;
  columns: number;
  quality_score: number;
  is_synthetic_demo: boolean;
  schema_report: SchemaReport;
  wizard_config: WizardConfig;
  created_at?: string;
}

export interface ExperimentRun {
  id: string;
  workspace_id: string;
  dataset_id: string;
  model_name: string;
  task_type: string;
  model_version: string;
  split_strategy: string;
  feature_config: Record<string, unknown>;
  hyperparameters: Record<string, unknown>;
  metrics: Record<string, any>;
  cv_summary?: { metric: string; mean: number; std: number; folds: number } | null;
  tuning_summary?: {
    mode: string;
    scoring: string;
    best_params: Record<string, unknown>;
    baseline_cv_score: number;
    tuned_cv_score: number;
    duration_sec: number;
  } | null;
  calibration_summary?: { method: string; brier_before: number; brier_after: number } | null;
  training_duration_sec: number;
  is_selected: boolean;
  created_at?: string;
}

export interface ModelVersion {
  id: string;
  workspace_id: string;
  dataset_id: string;
  experiment_id?: string | null;
  version: string;
  algorithm: string;
  task_type: string;
  feature_schema: {
    raw_input_columns: string[];
    expected_feature_columns: string[];
    feature_names_out: string[];
    numeric_columns: string[];
    categorical_columns: string[];
    target_col: string | null;
    excluded_cols: string[];
    class_labels: string[];
  };
  metrics: Record<string, any>;
  status: "active" | "staged" | "archived";
  created_at?: string;
}

export interface PredictionRecord {
  id: string;
  workspace_id: string;
  transaction_ref: string;
  model_id: string;
  model_version: string;
  source: string;
  tx_type: string;
  amount: number;
  fraud_probability: number;
  risk_level: "LOW" | "MEDIUM" | "HIGH";
  recommended_action: string;
  estimated_exposure: number;
  latency_ms: number;
  analyst_status: "OPEN" | "CONFIRMED_FRAUD" | "CONFIRMED_LEGIT" | "ESCALATED";
  analyst_action: string;
  actual_label?: number | null;
  created_at?: string;
  input_payload?: Record<string, unknown>;
  explanation_summary?: {
    method_label?: string;
    is_shap?: boolean;
    human_reasons?: string[];
    contributions?: Array<{ Feature: string; Contribution: number; Direction: string }>;
  };
  notes?: Array<{
    id: string;
    analyst_name: string;
    decision: string;
    note: string;
    created_at?: string;
  }>;
}

export interface AuditLogEntry {
  id: string;
  workspace_id: string;
  actor: string;
  action_type: string;
  entity_type: string;
  entity_id: string;
  details: Record<string, unknown>;
  created_at?: string;
}
