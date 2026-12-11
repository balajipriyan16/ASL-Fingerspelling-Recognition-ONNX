"""Structured logging manager with writable user-data file rotation and UI log ring buffer."""

from __future__ import annotations

import logging
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.services.config_manager import get_user_data_dir

_RECENT_LOGS: deque[str] = deque(maxlen=300)
_CONFIGURED = False


class _RingBufferHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            _RECENT_LOGS.append(self.format(record))
        except Exception:
            pass


def setup_logging(user_data_subdir: str = "ASLFingerspelling", level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide logger writing to user-data directory."""
    global _CONFIGURED
    logger = logging.getLogger("asl_app")
    if _CONFIGURED:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    ring_handler = _RingBufferHandler()
    ring_handler.setFormatter(fmt)
    logger.addHandler(ring_handler)

    try:
        log_dir = get_user_data_dir(user_data_subdir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "asl_app.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except Exception as exc:
        logger.warning("Could not initialize file log handler: %s", exc)

    _CONFIGURED = True
    logger.info("Application logging initialized.")
    return logger


def get_logger(name: str) -> logging.Logger:
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(f"asl_app.{name}")


def get_recent_logs(limit: int = 100) -> list[str]:
    items = list(_RECENT_LOGS)
    return items[-limit:]


def get_log_file_path(user_data_subdir: str = "ASLFingerspelling") -> Path:
    return get_user_data_dir(user_data_subdir) / "logs" / "asl_app.log"
