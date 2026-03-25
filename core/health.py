"""Health check manager for FaceVoice subsystems.

Tracks heartbeats from each subsystem and provides a unified health
status for the GUI status bar and diagnostics.

Usage::

    health = HealthManager()
    health.heartbeat("camera")           # called by camera thread each frame
    health.heartbeat("face_pipeline")    # called by processor thread
    health.heartbeat("voice")            # called by voice manager

    status = health.get_health()
    # {"camera": True, "face_pipeline": True, "voice": False, "database": True}
"""

import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

# Default staleness thresholds (seconds without heartbeat → unhealthy).
_DEFAULT_THRESHOLDS = {
    "camera": 3.0,
    "face_pipeline": 5.0,
    "voice": 30.0,
    "database": 60.0,
}


class HealthManager:
    """Monitors the liveness of each subsystem via heartbeats.

    Thread-safe: heartbeats can be sent from any thread.

    Parameters
    ----------
    thresholds : dict, optional
        Override default staleness thresholds per subsystem.
    """

    def __init__(
        self,
        thresholds: Optional[dict[str, float]] = None,
    ) -> None:
        self._thresholds = {**_DEFAULT_THRESHOLDS, **(thresholds or {})}
        self._heartbeats: dict[str, float] = {}
        self._lock = threading.Lock()
        self._db_check: Optional[callable] = None

    def set_db_check(self, check_fn: callable) -> None:
        """Register a callable that returns True if the database is healthy.

        This is called lazily by ``get_health()`` for the ``"database"`` key.
        """
        self._db_check = check_fn

    def heartbeat(self, subsystem: str) -> None:
        """Record a heartbeat for *subsystem*.

        Call this from the subsystem's hot loop (e.g. every frame for camera,
        every processed frame for pipeline).
        """
        with self._lock:
            self._heartbeats[subsystem] = time.monotonic()

    def get_health(self) -> dict[str, bool]:
        """Return a snapshot of each subsystem's health.

        A subsystem is healthy if it sent a heartbeat within its threshold.
        Subsystems that have never sent a heartbeat are unhealthy.
        """
        now = time.monotonic()
        status: dict[str, bool] = {}

        with self._lock:
            for name, threshold in self._thresholds.items():
                if name == "database":
                    status[name] = self._check_database()
                    continue

                last = self._heartbeats.get(name)
                if last is None:
                    status[name] = False
                else:
                    status[name] = (now - last) <= threshold

        return status

    def is_healthy(self) -> bool:
        """Return True if all subsystems are healthy."""
        return all(self.get_health().values())

    def summary(self) -> str:
        """Human-readable one-liner: 'camera=OK pipeline=OK voice=FAIL db=OK'."""
        health = self.get_health()
        parts = []
        short_names = {
            "camera": "cam",
            "face_pipeline": "face",
            "voice": "voice",
            "database": "db",
        }
        for key, ok in health.items():
            tag = short_names.get(key, key)
            parts.append(f"{tag}={'OK' if ok else 'FAIL'}")
        return "  ".join(parts)

    # ── internal ──────────────────────────────────────────────────

    def _check_database(self) -> bool:
        """Run the registered database check, if any."""
        if self._db_check is None:
            return True  # Assume healthy if no check registered.
        try:
            return bool(self._db_check())
        except Exception:
            logger.debug("Database health check failed", exc_info=True)
            return False
