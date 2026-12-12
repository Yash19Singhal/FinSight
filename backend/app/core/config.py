"""Backend runtime configuration for FinSight 2.0."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = BACKEND_DIR / "storage"
DATASETS_STORAGE_DIR = STORAGE_DIR / "datasets"
MODELS_STORAGE_DIR = STORAGE_DIR / "models"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DATASETS_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_database_url() -> str:
    raw = os.getenv("DATABASE_URL", "").strip()
    if raw:
        # Normalize postgresql:// to SQLAlchemy pg8000 driver if no explicit driver provided
        if raw.startswith("postgresql://"):
            return raw.replace("postgresql://", "postgresql+pg8000://", 1)
        if raw.startswith("postgres://"):
            return raw.replace("postgres://", "postgresql+pg8000://", 1)
        return raw
    sqlite_path = (STORAGE_DIR / "finsight2.db").resolve()
    return f"sqlite:///{sqlite_path.as_posix()}"


DATABASE_URL = _resolve_database_url()
MAX_UPLOAD_BYTES = int(os.getenv("FINSIGHT_MAX_UPLOAD_MB", "100")) * 1024 * 1024
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "FINSIGHT_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001",
    ).split(",")
    if origin.strip()
]
APP_VERSION = "2.0.0"
