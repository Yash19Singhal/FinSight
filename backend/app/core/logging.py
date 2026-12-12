"""Structured logging configuration for FinSight 2.0."""

from __future__ import annotations

import logging
import sys


def configure_logging() -> logging.Logger:
    """Configure structured key-value logging without leaking sensitive payloads."""
    logger = logging.getLogger("finsight")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | level=%(levelname)s | logger=%(name)s | msg=%(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


logger = configure_logging()
