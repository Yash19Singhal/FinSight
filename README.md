# FinSight — Intelligent Transaction Risk & Fraud Detection Engine

FinSight is an end-to-end machine learning and fintech risk assessment platform built with Python, Scikit-learn, XGBoost, Imbalanced-learn, SHAP, Plotly, SQLite, and Streamlit. It evaluates financial transactions for fraud risk, converts model probabilities into configurable operational decisions, explains individual predictions, supports bulk CSV scoring, and monitors input drift.

> **Important Disclosure:** The primary demonstration dataset is based on **PaySim**, a **synthetic** mobile-money transaction simulator (`ealaxi/paysim1`). FinSight includes a deterministic synthetic PaySim-compatible demo generator for cloud and zero-setup execution. Demo metrics and predictions illustrate ML fraud-detection workflows and do **not** represent real banking fraud performance.

---

## Problem Statement

Payment platforms and fintech risk teams process high transaction volumes where fraudulent events are rare (severe class imbalance), raw accuracy is misleading, and blocking legitimate users incurs customer friction. Teams need a unified workflow that:
- Trains leakage-free models using **decision-time** features only.
- Evaluates models with **PR-AUC**, precision, recall, and false-positive vs. false-negative business cost.
- Separates model probability estimation from configurable **business decision policies** (`APPROVE`, `MANUAL REVIEW`, `DECLINE`).
- Explains *why* a transaction was flagged and monitors incoming feature drift.

---

## Key Features

1. **Overview Dashboard**: Live KPIs (transactions analyzed, high-risk flags, fraud rate, transaction volume, risk-weighted exposure, Precision, Recall, PR-AUC), temporal volume trends, type-level fraud rates, risk zone distributions, and top flagged transactions.
2. **Data Management**: Built-in synthetic PaySim demo generator, optional local PaySim sampling, custom CSV upload with binary target selection, missing/duplicate diagnostics, class imbalance inspection, and automatic exclusion of identifiers and post-transaction leakage fields (`nameOrig`, `nameDest`, `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`).
3. **Exploratory Data Analysis (EDA)**: Interactive Plotly visualizations for class balance, log-scaled amount distributions, channel fraud patterns, hourly activity, missingness, and correlation heatmaps.
4. **Machine Learning Engine**: Compares Logistic Regression, Random Forest, and XGBoost on a chronological split (ordered by `step` when available), with class weighting (default) and optional SMOTE applied strictly to training folds.
5. **Transaction Risk Prediction & Business Decision Engine**: Real-time inference on single transactions with configurable risk cutoffs (illustrative defaults: `<20%` Approve, `20–70%` Manual Review, `>=70%` Decline) and probability-weighted exposure estimation.
6. **Explainable AI**: SHAP (`TreeExplainer` / `LinearExplainer`) for global feature importance and individual transaction risk drivers, with an accurately labeled model-intrinsic fallback when SHAP is unavailable.
7. **Bulk Transaction Analysis**: Batch CSV scoring with missing-value/unseen-category resilience, risk filtering, exposure aggregation, and CSV export.
8. **Model Monitoring**: SQLite-backed prediction logging, Population Stability Index (PSI) & Kolmogorov-Smirnov (KS) drift warnings, and labeled ground-truth evaluation clearly separated from drift alerts.

---

## Architecture Diagram

```mermaid
flowchart LR
    UI["Streamlit Multipage UI (app.py + pages/)"] --> State["Session & Cache Layer (src/state.py)"]
    UI --> Data["Data Loader & Validator (src/data_loader.py)"]
    Data --> FE["Decision-Time Feature Eng. (src/feature_engineering.py)"]
    FE --> Prep["Chronological Split & ColumnTransformer (src/preprocessing.py)"]
    Prep --> Train["Model Training: LR / RF / XGBoost (src/model_training.py)"]
    Train --> Eval["PR-AUC & Business Cost Eval (src/evaluation.py)"]
    Train --> Pred["Single & Bulk Inference (src/prediction.py)"]
    Pred --> Dec["Business Decision Engine (src/decision_engine.py)"]
    Pred --> XAI["SHAP & Local Explainability (src/explainability.py)"]
    Pred --> DB["SQLite Telemetry (src/storage.py)"]
    DB --> Mon["Drift PSI/KS & Ground Truth (src/monitoring.py)"]
```

---

## ML Workflow & Leakage Prevention

1. **Leakage & Identifier Filtering**: Excludes `nameOrig`, `nameDest`, `isFlaggedFraud`, and post-transaction settlement balances (`newbalanceOrig`, `newbalanceDest`).
2. **Decision-Time Feature Engineering**: Computes `log_amount`, `amount_to_orig_balance_ratio`, `orig_balance_remaining_est`, `exceeds_orig_balance`, `exact_drain_flag`, `orig_zero_balance_flag`, `dest_zero_balance_flag`, `hour_of_day`, and `is_high_risk_type` strictly per row from pre-transaction inputs.
3. **Chronological Train/Test Split**: Sorts by `step` so earlier hours train the model and later hours evaluate generalization.
4. **Fit-on-Train Preprocessing**: Median/most-frequent imputation, scaling, one-hot encoding (`handle_unknown="ignore"`), and optional SMOTE are fit exclusively on training data.

---

## Dataset Information

- **Primary Reference Dataset**: PaySim (`PS_20174392719_1491204439457_log.csv` — [Kaggle PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1))
- **Columns**: `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`
- **Target**: `isFraud` (configurable for custom CSV uploads)
- Large CSV datasets are excluded from Git via `.gitignore`; cloud deployments boot immediately using the built-in synthetic PaySim demo generator.

---

## Model Evaluation Methodology

Because legitimate transactions vastly outnumber fraud, accuracy is misleading. FinSight evaluates held-out performance using:
- **PR-AUC (Average Precision)** as the primary model-ranking metric.
- **Precision, Recall, F1-Score, ROC-AUC**, and **Confusion Matrix**.
- **Estimated Business Cost**: `False Positives × Review Friction Cost + Sum(Missed Fraud Amounts)`.

---

## Technology Stack

- **Language**: Python 3.11+
- **ML & XAI**: Scikit-learn, XGBoost, Imbalanced-learn (SMOTE), SHAP, SciPy
- **Data & Persistence**: Pandas, NumPy, SQLite
- **Frontend & Charts**: Streamlit, Plotly
- **Testing**: Pytest

---

## Installation & Local Execution

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd FinSight

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run tests
pytest -v

# 5. Launch FinSight
streamlit run app.py
```

---

## Deployment Instructions (Streamlit Community Cloud)

1. Push the repository to a public GitHub repository (ensure large `.csv` files and `.venv/` remain ignored by `.gitignore`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app**, select the repository, branch (`main`), and main file path `app.py`.
4. Deploy — no external API keys or local paths are required.

---

## Screenshots

- *Overview Dashboard, Model Comparison, Transaction Risk Prediction, SHAP Explainability, Bulk Analysis, and Drift Monitoring views are rendered live in the deployed Streamlit interface.*

---

## Limitations & Future Enhancements

### Limitations
- PaySim is a synthetic dataset; patterns learned in demo mode do not generalize directly to live banking card/ACH rails.
- Default policy thresholds (`20%` / `70%`) are illustrative and require calibration against institution-specific loss and review costs.
- FinSight does not automatically retrain models in production; drift alerts require human review.

### Future Enhancements
- Behavioral velocity aggregations over sliding customer windows (e.g., 1h/24h transaction counts).
- Probability calibration (`CalibratedClassifierCV`) for tighter expected-loss estimation.
- Cost-optimal threshold search directly on validation Precision-Recall curves.
