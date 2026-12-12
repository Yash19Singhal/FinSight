"""Central configuration constants for FinSight."""

from pathlib import Path

APP_TITLE = "FinSight"
APP_TAGLINE = "Intelligent Transaction Risk & Fraud Detection"
APP_VERSION = "1.0.0"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
LOCAL_PAYSIM_PATH = ROOT_DIR / "PS_20174392719_1491204439457_log.csv"
DB_PATH = DATA_DIR / "finsight.db"

# Theme palette (Dark Navy Fintech SaaS)
THEME = {
    "bg_primary": "#0A1120",
    "bg_card": "#111C33",
    "bg_elevated": "#162442",
    "border": "#1E293B",
    "accent_blue": "#2563EB",
    "accent_cyan": "#38BDF8",
    "text_primary": "#F1F5F9",
    "text_muted": "#94A3B8",
    "risk_low": "#10B981",
    "risk_medium": "#F59E0B",
    "risk_high": "#EF4444",
}

# PaySim schema & leakage rules
PAYSIM_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

PAYSIM_TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

# Columns excluded by default to prevent target leakage and identifier overfitting
DEFAULT_EXCLUDED_COLUMNS = {
    "nameorig",
    "namedest",
    "newbalanceorig",
    "newbalancedest",
    "isflaggedfraud",
}

# Illustrative business decision thresholds
DEFAULT_LOW_THRESHOLD = 0.20
DEFAULT_HIGH_THRESHOLD = 0.70

# Risk categories & recommended actions
RISK_LOW = "LOW"
RISK_MEDIUM = "MEDIUM"
RISK_HIGH = "HIGH"

ACTION_APPROVE = "APPROVE"
ACTION_REVIEW = "MANUAL REVIEW"
ACTION_DECLINE = "DECLINE"

# Default synthetic demo disclosure
DEMO_DISCLOSURE = (
    "Demo Mode Notice: PaySim is a synthetic mobile-money transaction dataset, and the built-in "
    "demo generator produces synthetic PaySim-compatible transactions. Metrics and predictions shown "
    "on demo data are for demonstration and validation only—not real banking fraud performance."
)
