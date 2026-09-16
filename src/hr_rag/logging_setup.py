"""Structured logging used by every stage of the pipeline.

``configure_logging`` is idempotent, so calling it from an Airflow task, from a
script or from a test never installs duplicate handlers.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from .config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s"
_CONFIGURED = False


def configure_logging(level: str | None = None) -> None:
    """Attach a console handler and a rotating-friendly file handler once.

    Args:
        level: Optional override of the configured log level.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    Path(settings.log_file).parent.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(getattr(logging, (level or settings.log_level).upper(), logging.INFO))

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(console)

    file_handler = logging.FileHandler(settings.log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root.addHandler(file_handler)

    # Third-party libraries are chatty at INFO; keep the pipeline output readable.
    for noisy in ("kafka", "httpx", "httpcore", "chromadb", "urllib3", "great_expectations"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for ``name``."""
    configure_logging()
    return logging.getLogger(name)
