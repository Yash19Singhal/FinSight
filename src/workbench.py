"""FinSight 2.0 Advanced ML Workbench: Binary, Multiclass, Regression, Anomaly Detection, Tuning & Calibration."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.feature_engineering import engineer_features
from src.preprocessing import normalize_binary_target

try:
    from imblearn.over_sampling import SMOTE

    SMOTE_AVAILABLE = True
except Exception:
    SMOTE_AVAILABLE = False

try:
    from xgboost import XGBClassifier, XGBRegressor

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


TASK_BINARY = "binary_classification"
TASK_MULTICLASS = "multiclass_classification"
TASK_REGRESSION = "regression"
TASK_ANOMALY = "anomaly_detection"

MODELS_BY_TASK: dict[str, list[str]] = {
    TASK_BINARY: [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        *(["XGBoost"] if XGBOOST_AVAILABLE else []),
    ],
    TASK_MULTICLASS: [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        *(["XGBoost"] if XGBOOST_AVAILABLE else []),
    ],
    TASK_REGRESSION: [
        "Linear Regression",
        "Random Forest Regressor",
        "Gradient Boosting Regressor",
        *(["XGBoost Regressor"] if XGBOOST_AVAILABLE else []),
    ],
    TASK_ANOMALY: [
        "Isolation Forest",
        "Local Outlier Factor",
    ],
}


class IQRClipper(BaseEstimator, TransformerMixin):
    """Fit IQR bounds strictly on training numeric matrix to cap extreme outliers."""

    def __init__(self, factor: float = 3.0):
        self.factor = factor

    def fit(self, X: np.ndarray, y: Any = None) -> "IQRClipper":
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = np.maximum(q3 - q1, 1e-6)
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)


@dataclass
class WorkbenchConfig:
    task_type: str = TASK_BINARY
    target_col: str | None = "isFraud"
    identifier_cols: list[str] = field(default_factory=list)
    excluded_cols: list[str] = field(default_factory=list)
    datetime_cols: list[str] = field(default_factory=list)
    split_mode: str = "chronological"  # chronological | stratified | random
    time_col: str | None = "step"
    test_size: float = 0.20
    numeric_imputer: str = "median"  # median | mean
    numeric_scaler: str = "standard"  # standard | robust | none
    clip_outliers: bool = False
    categorical_encoder: str = "onehot"  # onehot | ordinal
    feature_selection: str = "none"  # none | correlation | mutual_info | model_importance
    max_features: int | None = None
    apply_feature_engineering: bool = True
    use_smote: bool = False
    calibration_method: str = "none"  # none | platt | isotonic
    tuning_mode: str = "none"  # none | random | grid
    tuning_budget: int = 8
    run_cv: bool = True
    contamination: float = 0.02
    decision_threshold: float = 0.50
    fp_cost: float = 15.0
    fn_cost: float = 500.0
    random_state: int = 42


@dataclass
class WorkbenchExperimentResult:
    model_name: str
    task_type: str
    estimator: Any
    preprocessor: ColumnTransformer
    feature_selector: Any
    selected_feature_indices: list[int]
    feature_names_out: list[str]
    raw_input_columns: list[str]
    expected_feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    target_col: str | None
    excluded_cols: list[str]
    config: WorkbenchConfig
    split_strategy: str
    training_time_sec: float
    train_size: int
    test_size: int
    metrics: dict[str, Any]
    cv_summary: dict[str, Any] | None
    tuning_summary: dict[str, Any] | None
    calibration_summary: dict[str, Any] | None
    hyperparameters: dict[str, Any]
    X_train_sample: np.ndarray
    X_test_transformed: np.ndarray
    y_test: np.ndarray | None
    y_test_score: np.ndarray  # fraud prob, predicted value, or anomaly score [0,1]
    test_metadata_df: pd.DataFrame
    class_labels: list[str] = field(default_factory=list)


def _expand_datetime_features(df: pd.DataFrame, datetime_cols: list[str]) -> pd.DataFrame:
    """Convert datetime columns into leakage-free calendar numeric features."""
    out = df.copy()
    for col in datetime_cols:
        if col not in out.columns:
            continue
        parsed = pd.to_datetime(out[col], errors="coerce")
        out[f"{col}_hour"] = parsed.dt.hour.fillna(0).astype(int)
        out[f"{col}_dayofweek"] = parsed.dt.dayofweek.fillna(0).astype(int)
        out[f"{col}_day"] = parsed.dt.day.fillna(1).astype(int)
        out = out.drop(columns=[col])
    return out


def _build_workbench_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    cfg: WorkbenchConfig,
) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=cfg.numeric_imputer if cfg.numeric_imputer in {"median", "mean"} else "median"))
        ]
        if cfg.clip_outliers:
            num_steps.append(("clipper", IQRClipper(factor=3.0)))
        if cfg.numeric_scaler == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif cfg.numeric_scaler == "robust":
            num_steps.append(("scaler", RobustScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        if cfg.categorical_encoder == "ordinal":
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        else:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", enc),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No numeric or categorical feature columns remain after exclusions.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_estimator_for_task(model_name: str, task_type: str, y_train: np.ndarray | None, cfg: WorkbenchConfig) -> Any:
    seed = cfg.random_state
    if task_type in {TASK_BINARY, TASK_MULTICLASS}:
        cw = None if cfg.use_smote else "balanced"
        if model_name == "Logistic Regression":
            return LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed)
        if model_name == "Decision Tree":
            return DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, class_weight=cw, random_state=seed)
        if model_name == "Random Forest":
            return RandomForestClassifier(
                n_estimators=120, max_depth=12, min_samples_leaf=4,
                class_weight="balanced_subsample" if not cfg.use_smote else None,
                n_jobs=1, random_state=seed,
            )
        if model_name == "Gradient Boosting":
            return GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=seed)
        if model_name == "XGBoost":
            if not XGBOOST_AVAILABLE:
                raise RuntimeError("XGBoost is unavailable.")
            if task_type == TASK_BINARY and y_train is not None and not cfg.use_smote:
                n_pos = int((y_train == 1).sum())
                n_neg = int((y_train == 0).sum())
                spw = float(n_neg / max(1, n_pos))
            else:
                spw = 1.0
            return XGBClassifier(
                n_estimators=140, max_depth=5, learning_rate=0.08,
                subsample=0.85, colsample_bytree=0.85,
                scale_pos_weight=spw, eval_metric="logloss",
                n_jobs=1, random_state=seed,
            )

    if task_type == TASK_REGRESSION:
        if model_name == "Linear Regression":
            return LinearRegression()
        if model_name == "Random Forest Regressor":
            return RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=3, n_jobs=1, random_state=seed)
        if model_name == "Gradient Boosting Regressor":
            return GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=seed)
        if model_name == "XGBoost Regressor":
            return XGBRegressor(n_estimators=140, max_depth=5, learning_rate=0.08, n_jobs=1, random_state=seed)

    if task_type == TASK_ANOMALY:
        contam = float(np.clip(cfg.contamination, 0.005, 0.25))
        if model_name == "Isolation Forest":
            return IsolationForest(n_estimators=120, contamination=contam, random_state=seed, n_jobs=1)
        if model_name == "Local Outlier Factor":
            return LocalOutlierFactor(n_neighbors=20, contamination=contam, novelty=True, n_jobs=1)

    raise ValueError(f"Unsupported model '{model_name}' for task '{task_type}'.")


def _get_param_grid(model_name: str, task_type: str) -> dict[str, list[Any]]:
    if model_name == "Logistic Regression":
        return {"C": [0.1, 0.5, 1.0, 3.0, 10.0]}
    if model_name == "Decision Tree":
        return {"max_depth": [5, 8, 12, 16], "min_samples_leaf": [2, 5, 10]}
    if model_name in {"Random Forest", "Random Forest Regressor"}:
        return {"n_estimators": [100, 160, 220], "max_depth": [8, 12, 16], "min_samples_leaf": [2, 4, 8]}
    if model_name in {"Gradient Boosting", "Gradient Boosting Regressor"}:
        return {"n_estimators": [80, 120, 180], "max_depth": [3, 4, 5], "learning_rate": [0.05, 0.08, 0.12]}
    if model_name in {"XGBoost", "XGBoost Regressor"}:
        return {"n_estimators": [100, 160, 220], "max_depth": [4, 5, 7], "learning_rate": [0.05, 0.08, 0.12]}
    return {}


def _apply_feature_selection(
    X_train: np.ndarray,
    y_train: np.ndarray | None,
    feature_names: list[str],
    cfg: WorkbenchConfig,
) -> tuple[Any, list[int], list[str]]:
    """Select features using training split only."""
    n_features = X_train.shape[1]
    all_idx = list(range(n_features))
    if cfg.feature_selection == "none" or y_train is None or cfg.task_type == TASK_ANOMALY or n_features <= 2:
        return None, all_idx, feature_names

    k = cfg.max_features or max(2, min(n_features, max(3, int(round(n_features * 0.75)))))
    k = min(k, n_features)

    if cfg.feature_selection == "correlation":
        corrs = np.array(
            [
                abs(np.corrcoef(X_train[:, i], y_train)[0, 1])
                if np.std(X_train[:, i]) > 1e-9
                else 0.0
                for i in range(n_features)
            ]
        )
        corrs = np.nan_to_num(corrs, nan=0.0)
        selected_idx = sorted(np.argsort(-corrs)[:k].tolist())
        return ("correlation", selected_idx), selected_idx, [feature_names[i] for i in selected_idx]

    if cfg.feature_selection == "mutual_info":
        score_fn = mutual_info_regression if cfg.task_type == TASK_REGRESSION else mutual_info_classif
        selector = SelectKBest(score_func=score_fn, k=k)
        selector.fit(X_train, y_train)
        selected_idx = np.where(selector.get_support())[0].tolist()
        if not selected_idx:
            selected_idx = all_idx
        return selector, selected_idx, [feature_names[i] for i in selected_idx]

    if cfg.feature_selection == "model_importance":
        base_est = (
            RandomForestRegressor(n_estimators=60, max_depth=8, random_state=cfg.random_state, n_jobs=1)
            if cfg.task_type == TASK_REGRESSION
            else RandomForestClassifier(n_estimators=60, max_depth=8, class_weight="balanced", random_state=cfg.random_state, n_jobs=1)
        )
        selector = SelectFromModel(base_est, max_features=k, threshold=-np.inf)
        selector.fit(X_train, y_train)
        selected_idx = np.where(selector.get_support())[0].tolist()
        if not selected_idx:
            selected_idx = all_idx
        return selector, selected_idx, [feature_names[i] for i in selected_idx]

    return None, all_idx, feature_names


def _transform_with_selector(selector: Any, X: np.ndarray) -> np.ndarray:
    if selector is None:
        return X
    if isinstance(selector, tuple) and selector[0] == "correlation":
        return X[:, selector[1]]
    return selector.transform(X)


def _evaluate_task_metrics(
    task_type: str,
    y_true: np.ndarray | None,
    y_score: np.ndarray,
    y_pred_class: np.ndarray | None,
    cfg: WorkbenchConfig,
    amounts: np.ndarray | None = None,
    class_labels: list[str] | None = None,
    y_prob_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    if task_type == TASK_BINARY and y_true is not None:
        prob = np.clip(y_score, 0.0, 1.0)
        pred = (prob >= cfg.decision_threshold).astype(int)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        fpr_val = float(fp / max(1, fp + tn))
        fnr_val = float(fn / max(1, fn + tp))
        has_both = len(np.unique(y_true)) == 2
        pr_p, pr_r, pr_t = precision_recall_curve(y_true, prob) if has_both else (np.array([1.0]), np.array([1.0]), np.array([0.5]))
        roc_fpr, roc_tpr, _ = roc_curve(y_true, prob) if has_both else (np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.5]))
        cal_true, cal_pred = calibration_curve(y_true, prob, n_bins=8, strategy="quantile") if has_both and len(y_true) >= 20 else (np.array([]), np.array([]))
        brier = float(brier_score_loss(y_true, prob))

        if amounts is not None:
            fn_loss = float(amounts[(y_true == 1) & (pred == 0)].sum())
            prevented = float(amounts[(y_true == 1) & (pred == 1)].sum())
        else:
            fn_loss = float(fn * cfg.fn_cost)
            prevented = float(tp * cfg.fn_cost)
        fp_total = float(fp * cfg.fp_cost)

        return {
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, pred, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_true, prob)) if has_both else 0.0, 4),
            "roc_auc": round(float(roc_auc_score(y_true, prob)) if has_both else 0.0, 4),
            "brier_score": round(brier, 4),
            "false_positive_rate": round(fpr_val, 4),
            "false_negative_rate": round(fnr_val, 4),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "confusion_matrix": cm.tolist(),
            "pr_curve": [{"recall": float(r), "precision": float(p)} for p, r in zip(pr_p[::max(1, len(pr_p)//40)], pr_r[::max(1, len(pr_r)//40)])],
            "roc_curve": [{"fpr": float(f), "tpr": float(t)} for f, t in zip(roc_fpr[::max(1, len(roc_fpr)//40)], roc_tpr[::max(1, len(roc_tpr)//40)])],
            "calibration_curve": [{"prob_pred": float(cp), "prob_true": float(ct)} for ct, cp in zip(cal_true, cal_pred)],
            "estimated_business_cost": round(fn_loss + fp_total, 2),
            "prevented_loss": round(prevented, 2),
            "classification_report": classification_report(y_true, pred, zero_division=0, output_dict=True),
        }

    if task_type == TASK_MULTICLASS and y_true is not None and y_pred_class is not None:
        labels_idx = list(range(len(class_labels or np.unique(y_true))))
        cm = confusion_matrix(y_true, y_pred_class, labels=labels_idx)
        roc_auc_ovr = 0.0
        if y_prob_matrix is not None and len(np.unique(y_true)) > 1:
            try:
                roc_auc_ovr = float(roc_auc_score(y_true, y_prob_matrix, multi_class="ovr", average="weighted"))
            except Exception:
                roc_auc_ovr = 0.0
        return {
            "precision": round(float(precision_score(y_true, y_pred_class, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred_class, average="weighted", zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred_class, average="weighted", zero_division=0)), 4),
            "roc_auc": round(roc_auc_ovr, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(y_true, y_pred_class, zero_division=0, output_dict=True),
        }

    if task_type == TASK_REGRESSION and y_true is not None:
        mae = float(mean_absolute_error(y_true, y_score))
        mse = float(mean_squared_error(y_true, y_score))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_score))
        return {
            "mae": round(mae, 4),
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        }

    # Anomaly detection
    scores = np.clip(y_score, 0.0, 1.0)
    anomaly_pred = (scores >= 0.5).astype(int)
    hist_counts, hist_edges = np.histogram(scores, bins=10, range=(0.0, 1.0))
    res: dict[str, Any] = {
        "anomaly_count": int(anomaly_pred.sum()),
        "anomaly_rate": round(float(anomaly_pred.mean()), 4),
        "mean_anomaly_score": round(float(scores.mean()), 4),
        "detection_threshold": 0.50,
        "score_distribution": [
            {"bin": f"{hist_edges[i]:.1f}-{hist_edges[i+1]:.1f}", "count": int(hist_counts[i])}
            for i in range(len(hist_counts))
        ],
    }
    if y_true is not None and len(np.unique(y_true)) == 2:
        res["precision"] = round(float(precision_score(y_true, anomaly_pred, zero_division=0)), 4)
        res["recall"] = round(float(recall_score(y_true, anomaly_pred, zero_division=0)), 4)
        res["f1_score"] = round(float(f1_score(y_true, anomaly_pred, zero_division=0)), 4)
    return res


def run_workbench_experiment(
    df: pd.DataFrame,
    model_names: list[str],
    cfg: WorkbenchConfig,
) -> list[WorkbenchExperimentResult]:
    """Execute leak-free preprocessing, feature selection, tuning, calibration, and evaluation."""
    working = df.copy()

    # Optional target preparation
    y_all: np.ndarray | None = None
    class_labels: list[str] = []
    if cfg.task_type == TASK_BINARY:
        if not cfg.target_col or cfg.target_col not in working.columns:
            raise ValueError("Binary classification requires a valid target column.")
        working = working.dropna(subset=[cfg.target_col]).copy()
        y_all = normalize_binary_target(working[cfg.target_col]).to_numpy().astype(int)
        class_labels = ["0", "1"]
    elif cfg.task_type == TASK_MULTICLASS:
        if not cfg.target_col or cfg.target_col not in working.columns:
            raise ValueError("Multiclass classification requires a valid target column.")
        working = working.dropna(subset=[cfg.target_col]).copy()
        codes, uniques = pd.factorize(working[cfg.target_col].astype(str), sort=True)
        y_all = codes.astype(int)
        class_labels = [str(u) for u in uniques]
    elif cfg.task_type == TASK_REGRESSION:
        if not cfg.target_col or cfg.target_col not in working.columns:
            raise ValueError("Regression requires a valid numeric target column.")
        working[cfg.target_col] = pd.to_numeric(working[cfg.target_col], errors="coerce")
        working = working.dropna(subset=[cfg.target_col]).copy()
        y_all = working[cfg.target_col].to_numpy(dtype=float)
    elif cfg.task_type == TASK_ANOMALY:
        if cfg.target_col and cfg.target_col in working.columns and working[cfg.target_col].dropna().nunique() == 2:
            y_all = normalize_binary_target(working[cfg.target_col].ffill().bfill()).to_numpy().astype(int)

    excluded = set(cfg.excluded_cols) | set(cfg.identifier_cols)
    if cfg.target_col:
        excluded.add(cfg.target_col)

    raw_input_cols = [c for c in working.columns if c not in excluded]
    if not raw_input_cols:
        raise ValueError("No usable input features remain after excluding identifiers and excluded columns.")

    feat_df = working[raw_input_cols].copy()
    if cfg.datetime_cols:
        feat_df = _expand_datetime_features(feat_df, [c for c in cfg.datetime_cols if c in feat_df.columns])
    if cfg.apply_feature_engineering:
        feat_df = engineer_features(feat_df)

    numeric_cols = [c for c in feat_df.columns if pd.api.types.is_numeric_dtype(feat_df[c])]
    categorical_cols = [c for c in feat_df.columns if c not in numeric_cols]
    for c in categorical_cols:
        feat_df[c] = feat_df[c].where(feat_df[c].isna(), feat_df[c].astype(str))

    # Split dataset
    n_total = len(working)
    split_strategy = "Random split"
    idx_all = np.arange(n_total)

    if cfg.split_mode == "chronological" and cfg.time_col and cfg.time_col in working.columns:
        time_vals = pd.to_datetime(working[cfg.time_col], errors="coerce") if not pd.api.types.is_numeric_dtype(working[cfg.time_col]) else pd.to_numeric(working[cfg.time_col], errors="coerce")
        order = np.argsort(time_vals.fillna(time_vals.min()).to_numpy(), kind="mergesort")
        cut = max(1, min(n_total - 1, int(round(n_total * (1.0 - cfg.test_size)))))
        tr_idx, te_idx = order[:cut], order[cut:]
        # Ensure classification test/train both have >=2 classes
        if cfg.task_type in {TASK_BINARY, TASK_MULTICLASS} and y_all is not None:
            if len(np.unique(y_all[tr_idx])) < 2 or len(np.unique(y_all[te_idx])) < 2:
                tr_idx, te_idx = train_test_split(idx_all, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y_all)
                split_strategy = "Stratified split (chronological fallback: single class in split)"
            else:
                split_strategy = f"Chronological split (ordered by {cfg.time_col})"
        else:
            split_strategy = f"Chronological split (ordered by {cfg.time_col})"
    elif cfg.split_mode == "stratified" and cfg.task_type in {TASK_BINARY, TASK_MULTICLASS} and y_all is not None:
        tr_idx, te_idx = train_test_split(idx_all, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y_all)
        split_strategy = "Stratified split"
    else:
        tr_idx, te_idx = train_test_split(idx_all, test_size=cfg.test_size, random_state=cfg.random_state)
        split_strategy = "Random split"

    X_train_raw = feat_df.iloc[tr_idx].reset_index(drop=True)
    X_test_raw = feat_df.iloc[te_idx].reset_index(drop=True)
    y_train = y_all[tr_idx] if y_all is not None else None
    y_test = y_all[te_idx] if y_all is not None else None
    test_meta = working.iloc[te_idx].reset_index(drop=True)

    preprocessor = _build_workbench_preprocessor(numeric_cols, categorical_cols, cfg)
    X_train_mat = preprocessor.fit_transform(X_train_raw)
    X_test_mat = preprocessor.transform(X_test_raw)

    raw_names = list(preprocessor.get_feature_names_out())
    clean_names = [n.split("__", 1)[1] if "__" in n else n for n in raw_names]

    selector, selected_idx, selected_names = _apply_feature_selection(X_train_mat, y_train, clean_names, cfg)
    X_train_sel = _transform_with_selector(selector, X_train_mat)
    X_test_sel = _transform_with_selector(selector, X_test_mat)

    X_fit, y_fit = X_train_sel, y_train
    if cfg.use_smote and SMOTE_AVAILABLE and cfg.task_type in {TASK_BINARY, TASK_MULTICLASS} and y_train is not None:
        min_count = int(pd.Series(y_train).value_counts().min())
        if min_count >= 2:
            smote = SMOTE(random_state=cfg.random_state, k_neighbors=min(5, min_count - 1))
            X_fit, y_fit = smote.fit_resample(X_train_sel, y_train)

    rng = np.random.default_rng(cfg.random_state)
    bg_n = min(150, len(X_train_sel))
    X_train_sample = X_train_sel[rng.choice(len(X_train_sel), size=bg_n, replace=False)]

    amounts_test = (
        pd.to_numeric(test_meta["amount"], errors="coerce").fillna(0.0).to_numpy()
        if "amount" in test_meta.columns
        else None
    )

    results: list[WorkbenchExperimentResult] = []
    for model_name in model_names:
        t0 = time.perf_counter()
        base_est = _build_estimator_for_task(model_name, cfg.task_type, y_fit, cfg)
        tuning_summary: dict[str, Any] | None = None

        # Optional Hyperparameter Optimization on validation folds (within training split)
        if cfg.tuning_mode in {"random", "grid"} and cfg.task_type != TASK_ANOMALY and y_fit is not None:
            param_grid = _get_param_grid(model_name, cfg.task_type)
            if param_grid:
                scoring = "average_precision" if cfg.task_type == TASK_BINARY else ("f1_weighted" if cfg.task_type == TASK_MULTICLASS else "r2")
                baseline_cv = cross_val_score(base_est, X_fit, y_fit, cv=3, scoring=scoring, n_jobs=1)
                if cfg.tuning_mode == "grid":
                    search = GridSearchCV(base_est, param_grid, cv=3, scoring=scoring, n_jobs=1)
                else:
                    search = RandomizedSearchCV(base_est, param_grid, n_iter=min(cfg.tuning_budget, 8), cv=3, scoring=scoring, random_state=cfg.random_state, n_jobs=1)
                t_tune = time.perf_counter()
                search.fit(X_fit, y_fit)
                estimator = search.best_estimator_
                tuning_summary = {
                    "mode": cfg.tuning_mode,
                    "scoring": scoring,
                    "best_params": search.best_params_,
                    "baseline_cv_score": round(float(baseline_cv.mean()), 4),
                    "tuned_cv_score": round(float(search.best_score_), 4),
                    "duration_sec": round(time.perf_counter() - t_tune, 3),
                }
            else:
                estimator = base_est
                estimator.fit(X_fit, y_fit)
        else:
            estimator = base_est
            if cfg.task_type == TASK_ANOMALY:
                estimator.fit(X_fit)
            else:
                estimator.fit(X_fit, y_fit)

        # Optional Cross-Validation summary (on training split)
        cv_summary: dict[str, Any] | None = None
        if cfg.run_cv and cfg.task_type != TASK_ANOMALY and y_fit is not None and len(X_fit) >= 30:
            scoring = "average_precision" if cfg.task_type == TASK_BINARY else ("f1_weighted" if cfg.task_type == TASK_MULTICLASS else "r2")
            try:
                cv_scores = cross_val_score(estimator, X_fit, y_fit, cv=3, scoring=scoring, n_jobs=1)
                cv_summary = {
                    "metric": scoring,
                    "mean": round(float(cv_scores.mean()), 4),
                    "std": round(float(cv_scores.std()), 4),
                    "folds": 3,
                }
            except Exception:
                cv_summary = None

        # Optional Probability Calibration (Platt or Isotonic) on validation slice of training data
        calibration_summary: dict[str, Any] | None = None
        if (
            cfg.calibration_method in {"platt", "isotonic"}
            and cfg.task_type == TASK_BINARY
            and y_train is not None
            and len(X_train_sel) >= 60
        ):
            cal_method = "sigmoid" if cfg.calibration_method == "platt" else "isotonic"
            try:
                uncal_prob = np.clip(estimator.predict_proba(X_test_sel)[:, 1], 0.0, 1.0)
                uncal_brier = float(brier_score_loss(y_test, uncal_prob))
                # Fit calibration using CV inside training set (zero test leakage!)
                calibrated = CalibratedClassifierCV(
                    _build_estimator_for_task(model_name, cfg.task_type, y_fit, cfg),
                    method=cal_method,
                    cv=3,
                )
                calibrated.fit(X_fit, y_fit)
                estimator = calibrated
                cal_prob = np.clip(estimator.predict_proba(X_test_sel)[:, 1], 0.0, 1.0)
                cal_brier = float(brier_score_loss(y_test, cal_prob))
                calibration_summary = {
                    "method": cfg.calibration_method,
                    "brier_before": round(uncal_brier, 4),
                    "brier_after": round(cal_brier, 4),
                }
            except Exception:
                calibration_summary = None

        elapsed = round(time.perf_counter() - t0, 3)

        # Inference on held-out test set
        y_pred_class: np.ndarray | None = None
        y_prob_mat: np.ndarray | None = None
        if cfg.task_type == TASK_BINARY:
            y_score = np.clip(estimator.predict_proba(X_test_sel)[:, 1], 0.0, 1.0)
        elif cfg.task_type == TASK_MULTICLASS:
            y_prob_mat = estimator.predict_proba(X_test_sel)
            y_pred_class = np.argmax(y_prob_mat, axis=1)
            y_score = np.max(y_prob_mat, axis=1)
        elif cfg.task_type == TASK_REGRESSION:
            y_score = np.asarray(estimator.predict(X_test_sel), dtype=float)
        else:
            # Convert decision_function (higher = normal) into [0, 1] anomaly score (higher = more anomalous)
            raw_df = -estimator.decision_function(X_test_sel)
            min_s, max_s = float(np.min(raw_df)), float(np.max(raw_df))
            y_score = (raw_df - min_s) / max(1e-9, max_s - min_s)

        metrics = _evaluate_task_metrics(
            task_type=cfg.task_type,
            y_true=y_test,
            y_score=y_score,
            y_pred_class=y_pred_class,
            cfg=cfg,
            amounts=amounts_test,
            class_labels=class_labels,
            y_prob_matrix=y_prob_mat,
        )

        params_clean = {}
        if hasattr(estimator, "get_params"):
            for k, v in estimator.get_params(deep=False).items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    params_clean[k] = v

        results.append(
            WorkbenchExperimentResult(
                model_name=model_name,
                task_type=cfg.task_type,
                estimator=estimator,
                preprocessor=preprocessor,
                feature_selector=selector,
                selected_feature_indices=selected_idx,
                feature_names_out=selected_names,
                raw_input_columns=raw_input_cols,
                expected_feature_columns=list(feat_df.columns),
                numeric_columns=numeric_cols,
                categorical_columns=categorical_cols,
                target_col=cfg.target_col,
                excluded_cols=sorted(list(excluded)),
                config=cfg,
                split_strategy=split_strategy,
                training_time_sec=elapsed,
                train_size=int(len(X_train_sel)),
                test_size=int(len(X_test_sel)),
                metrics=metrics,
                cv_summary=cv_summary,
                tuning_summary=tuning_summary,
                calibration_summary=calibration_summary,
                hyperparameters=params_clean,
                X_train_sample=X_train_sample,
                X_test_transformed=X_test_sel,
                y_test=y_test,
                y_test_score=y_score,
                test_metadata_df=test_meta,
                class_labels=class_labels,
            )
        )

    return results
