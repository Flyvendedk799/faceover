"""Structured logging configuration for FaceVoice.

Provides a JSON-lines formatter with correlation IDs, component tags,
and timing information for production observability.

Usage::

    from core.logging_config import setup_logging
    setup_logging()           # human-readable (dev)
    setup_logging(json=True)  # JSON lines   (prod)
"""

import json
import logging
import threading
import time
import uuid
from typing import Optional

# ── Thread-local correlation context ──────────────────────────────

_context = threading.local()


def set_correlation_id(cid: Optional[str] = None) -> str:
    """Set or generate a correlation ID for the current thread.

    Returns the (new or provided) correlation ID.
    """
    cid = cid or uuid.uuid4().hex[:12]
    _context.correlation_id = cid
    return cid


def get_correlation_id() -> str:
    """Return the current thread's correlation ID, or '-'."""
    return getattr(_context, "correlation_id", "-")


# ── JSON formatter ────────────────────────────────────────────────


class JSONFormatter(logging.Formatter):
    """Emits each log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "cid": get_correlation_id(),
            "thread": record.threadName,
        }
        if record.exc_info and record.exc_info[0] is not None:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


# ── Human-readable formatter ─────────────────────────────────────


class DevFormatter(logging.Formatter):
    """Compact, coloured formatter for development."""

    FMT = "%(asctime)s  %(name)-32s  %(levelname)-7s  [%(cid)s]  %(message)s"
    DATE_FMT = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        record.cid = get_correlation_id()  # type: ignore[attr-defined]
        return super().format(record)


# ── Setup ─────────────────────────────────────────────────────────


def setup_logging(
    level: int = logging.INFO,
    json_format: bool = False,
) -> None:
    """Configure the root logger.

    Parameters
    ----------
    level : int
        Logging level (default INFO).
    json_format : bool
        If True, emit JSON lines. Otherwise, human-readable dev format.
    """
    root = logging.getLogger()
    root.setLevel(level)

    # Remove existing handlers.
    for h in root.handlers[:]:
        root.removeHandler(h)

    handler = logging.StreamHandler()
    if json_format:
        handler.setFormatter(JSONFormatter())
    else:
        fmt = DevFormatter(DevFormatter.FMT, datefmt=DevFormatter.DATE_FMT)
        handler.setFormatter(fmt)

    root.addHandler(handler)

    # Quieten noisy third-party loggers.
    for name in ("PIL", "urllib3", "insightface", "onnxruntime", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)

    # Enable DEBUG for our core modules to trace detection/tracking.
    for name in ("core.face.pipeline", "core.face.tracker",
                 "core.agents.vision_agent", "gui.desktop.app"):
        logging.getLogger(name).setLevel(logging.DEBUG)
