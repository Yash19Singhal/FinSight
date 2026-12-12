"""FastAPI application entrypoint for FinSight 2.0."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import router
from backend.app.core.config import APP_VERSION, CORS_ORIGINS
from backend.app.core.logging import logger
from backend.app.db.session import SessionLocal, init_database
from backend.app.services.bootstrap import ensure_demo_workspace_initialized


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Initializing FinSight 2.0 database and baseline ML workspace...")
    init_database()
    db = SessionLocal()
    try:
        ensure_demo_workspace_initialized(db)
    finally:
        db.close()
    yield
    logger.info("FinSight 2.0 backend shutting down.")


app = FastAPI(
    title="FinSight 2.0 Risk Intelligence API",
    description=(
        "Enterprise transaction risk assessment, universal dataset ML workbench, "
        "cost-sensitive decision intelligence, SHAP explainability, model registry, and drift monitoring."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def safe_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """Prevent internal paths or stack traces from leaking to API clients."""
    logger.error(f"Unhandled API error: {type(exc).__name__}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal processing error occurred. Check server logs for details."},
    )


app.include_router(router)
