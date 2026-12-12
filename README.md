# FinSight 2.0 — Enterprise Transaction Risk & Universal ML Intelligence Platform

FinSight 2.0 is a full-stack machine learning and financial risk intelligence platform. It preserves the original PaySim fraud detection engine (`src/` + Streamlit 1.0 UI) and upgrades it into an extensible service-oriented architecture featuring a **Next.js / TypeScript / Tailwind CSS** enterprise frontend, a **FastAPI** REST backend, **PostgreSQL / SQLAlchemy** persistence, a **Universal Dataset Intelligence Engine**, a multi-task **ML Workbench**, **Cost-Sensitive Decision Optimization**, **SHAP Explainability**, a SHA-256-verified **Model Registry**, **PSI/KS Data Drift Monitoring**, and a **Transaction Investigation & Audit Trail** workspace.

> **Portfolio Demonstration Disclosure:** FinSight is a portfolio and engineering demonstration system. It is **not** a certified production banking fraud prevention service. The default workspace bootstraps using a deterministic **synthetic PaySim-compatible dataset** (`ealaxi/paysim1` schema); demo metrics and predictions must not be represented as real banking performance.

---

## Architecture Overview

```mermaid
flowchart LR
    FE["Next.js 15 + React 19 + TypeScript + Tailwind + Recharts (frontend/)"] -->|"HTTP /api/v1/* Proxy"| API["FastAPI REST API + Pydantic v2 (backend/app/)"]
    API --> SVC["Service Layer: Datasets, Workbench, Registry, Prediction, Monitoring, Investigation"]
    SVC --> ML["Shared Python ML Core (src/): Dataset Intelligence, Feature Eng., Workbench, Decision Engine, SHAP, Drift"]
    SVC --> DB["SQLAlchemy ORM: PostgreSQL (DATABASE_URL) / SQLite Fallback"]
    SVC --> ART["SHA-256 Verified Artifact & Parquet Store (backend/storage/)"]
    ST["Legacy FinSight 1.0 Streamlit App (app.py + pages/)"] --> ML
```

---

## Key Features (FinSight 2.0)

1. **Universal Dataset Intelligence Engine**:
   - Drag-and-drop ingestion for **CSV**, **Excel (`.xlsx`)**, and **Parquet** files (safe parsing with configurable upload limits; uploaded files are never executed).
   - Automatic inference of numerical, categorical, datetime, identifier, constant, excessive-missing, candidate target, and leakage columns, plus an overall Dataset Quality Score (`0–100`).
   - **9-Step Configuration Wizard**: task selection, target selection, identifiers, exclusions, datetime expansion, split ratio, chronological/stratified/random splitting, configuration review, and validation.
   - **Strict Compatibility Enforcement**: unlabeled scoring rejects incompatible schemas with the exact missing column names instead of substituting or fabricating predictions.
2. **Advanced ML Workbench & Experiment Comparison**:
   - Tasks: **Binary Classification**, **Multiclass Classification**, **Regression**, and **Anomaly Detection** (`Isolation Forest`, `Local Outlier Factor`).
   - Fit-on-train preprocessing (`SimpleImputer`, `StandardScaler`, `RobustScaler`, `IQRClipper`, `OneHotEncoder`, `OrdinalEncoder`), feature selection (`correlation`, `mutual_info`, `model_importance`), optional training-only `SMOTE`, `RandomizedSearchCV` / `GridSearchCV` tuning, 3-fold CV, and **Platt / Isotonic Probability Calibration** with Brier score comparison.
   - Side-by-side experiment comparison across metrics, hyperparameters, feature configs, and training duration.
3. **Financial Decision Intelligence & Explainability**:
   - Separates ML probabilities from business action thresholds (`APPROVE`, `MANUAL REVIEW`, `DECLINE`).
   - **Cost-Sensitive Threshold Optimizer**: simulates expected fraud loss and operational review/false-positive cost across `0.10–0.95` to recommend a cost-optimal operating cutoff.
   - **SHAP Explainability**: global feature importance and per-transaction positive/negative risk drivers (`LinearExplainer` / `TreeExplainer`), with accurately labeled intrinsic fallbacks when unavailable.
4. **Model Registry & Lifecycle Management**:
   - Persists model artifacts (`joblib`) with SHA-256 integrity checks, version tags (`v1`, `v2`, ...), feature schemas, and metrics.
   - Supports promoting/rolling back to prior versions and deleting non-active models with confirmation.
5. **Prediction Monitoring & Data Drift**:
   - Tracks prediction volume, average score, latency, and decision mix.
   - Computes numeric **PSI + KS** drift, categorical **Total Variation Distance** + unseen category alerts, **missing-value drift**, and **prediction score drift**, clearly distinguished from verified ground-truth performance.
   - Never retrains models automatically without explicit analyst action.
6. **Transaction Investigation & Immutable Audit Trail**:
   - Paginated, searchable, filterable prediction queue with explanation drawers, analyst dispositions (`CONFIRMED_FRAUD`, `CONFIRMED_LEGIT`, `ESCALATED`), investigation notes, and workspace audit logs.

---

## Database Schema (SQLAlchemy ORM)

Defined in [`backend/app/db/models.py`](backend/app/db/models.py) and compatible with PostgreSQL (`DATABASE_URL`) or SQLite:

| Table | Purpose |
|---|---|
| `workspaces` | Isolated risk workspaces (`id`, `name`, `description`) |
| `datasets` | Dataset metadata, quality score, inferred `schema_report` JSON, `wizard_config` JSON |
| `experiment_runs` | Model runs, `feature_config`, `hyperparameters`, `metrics`, `cv_summary`, `tuning_summary`, `calibration_summary` |
| `model_versions` | Registered artifacts (`version`, `algorithm`, `artifact_filename`, `artifact_sha256`, `feature_schema`, `status`) |
| `transaction_predictions` | Scored transactions (`transaction_ref`, `fraud_probability`, `risk_level`, `recommended_action`, `latency_ms`, `analyst_status`, `actual_label`) |
| `investigation_notes` | Analyst case notes linked to `transaction_predictions` |
| `audit_logs` | Immutable governance trail (`actor`, `action_type`, `entity_type`, `entity_id`, `details`) |

---

## REST API Reference & Sample Requests

Interactive OpenAPI documentation is served at `http://localhost:8000/docs` and ReDoc at `http://localhost:8000/redoc`.

| Method & Path | Description |
|---|---|
| `GET /api/v1/health` | Service health, version, DB dialect, ML capability flags |
| `GET /api/v1/overview?workspace_id=ws_default` | Executive KPIs, Recharts time series/distributions, recent activity |
| `POST /api/v1/datasets/upload` | Multipart upload for `.csv`, `.xlsx`, `.parquet` + schema report |
| `PUT /api/v1/datasets/{id}/wizard` | Validate and save 9-step dataset wizard configuration |
| `POST /api/v1/datasets/compatibility-check` | Verify unlabeled file schema against active model |
| `POST /api/v1/workbench/train` | Train & evaluate selected models, optional tuning & calibration |
| `GET /api/v1/experiments` | List experiment runs for comparison |
| `GET /api/v1/models` / `POST /api/v1/models/{id}/activate` | Registry listing, promotion/rollback, and deletion |
| `POST /api/v1/predictions/single` | Real-time scoring + decision engine + SHAP explanation |
| `POST /api/v1/predictions/bulk` | Schema-validated unlabeled batch scoring + CSV export |
| `POST /api/v1/decisions/threshold-analysis` | Cost-sensitive threshold optimization curve |
| `GET /api/v1/explainability` | Global feature importance + local transaction contributions |
| `GET /api/v1/monitoring` / `POST /api/v1/monitoring/evaluate-batch` | Prediction telemetry, PSI/KS drift, and labeled evaluation |
| `GET /api/v1/investigations` / `PATCH /api/v1/investigations/{id}` | Paginated case queue and analyst disposition updates |
| `GET /api/v1/audit-logs` | Filtered workspace audit trail |

### Sample API Requests

```bash
# Score a single transaction
curl -X POST http://localhost:8000/api/v1/predictions/single \
  -H "Content-Type: application/json" \
  -d '{
    "workspace_id": "ws_default",
    "features": {
      "step": 410,
      "type": "TRANSFER",
      "amount": 325000.0,
      "oldbalanceOrg": 325000.0,
      "oldbalanceDest": 0.0
    },
    "low_threshold": 0.20,
    "high_threshold": 0.70
  }'

# Run cost-sensitive threshold analysis
curl -X POST "http://localhost:8000/api/v1/decisions/threshold-analysis?workspace_id=ws_default" \
  -H "Content-Type: application/json" \
  -d '{"fp_cost": 15, "fn_cost": 500, "investigation_cost": 25, "low_threshold": 0.20}'
```

---

## Installation & Running Locally

### Option A: Local Development (FastAPI + Next.js)

```bash
# 1. Backend setup
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Start FastAPI backend (port 8000)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 3. Frontend setup (in a second terminal)
cd frontend
npm install
npm run dev                     # http://localhost:3000
```

### Option B: Docker Compose (PostgreSQL + FastAPI + Next.js)

```bash
docker compose up --build
```

- Frontend UI: `http://localhost:3000`
- FastAPI OpenAPI Docs: `http://localhost:8000/docs`
- PostgreSQL: `localhost:5432`

### Option C: Legacy FinSight 1.0 Streamlit App

The original v1.0 Streamlit dashboard remains intact:
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Testing

```bash
# Shared ML & v1.0 pipeline tests
pytest -v tests/test_finsight.py

# FastAPI + SQLAlchemy + Universal Dataset + Multitask Workbench integration tests
pytest -v backend/app/tests/test_api.py

# Frontend route & production build verification
cd frontend && npm run test && npm run build
```

---

## Known Limitations

- Default PaySim baseline uses synthetic transactions; real payment rails require domain-calibrated historical chargeback/fraud labels.
- Synchronous training endpoints are tuned for portfolio-scale datasets (up to ~100 MB); multi-million-row training workloads would warrant an external distributed worker queue.
- Drift indicators (PSI/KS) highlight distribution shifts only and do not imply accuracy loss without verified ground-truth labels.
