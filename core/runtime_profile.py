"""Persistent machine-local runtime profile and startup diagnostics."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import config

logger = logging.getLogger(__name__)


class RuntimeProfile:
    """Stores machine-local runtime preferences and last known-good values."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or config.RUNTIME_PROFILE_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {
            "preferred_camera_index": None,
            "camera_width": config.CAMERA_WIDTH,
            "camera_height": config.CAMERA_HEIGHT,
            "camera_fps": config.CAMERA_FPS,
            "performance_mode": "balanced",
            "last_runtime_provider": "unknown",
        }
        self.load()

    @property
    def data(self) -> dict[str, Any]:
        return dict(self._data)

    def load(self) -> None:
        if not self._path.exists():
            return
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._data.update(loaded)
            # Upgrade old low-FPS defaults so newer builds can request 60fps again.
            if int(self._data.get("camera_fps", 0) or 0) < config.CAMERA_FPS:
                self._data["camera_fps"] = config.CAMERA_FPS
        except Exception:
            logger.debug("Failed to load runtime profile", exc_info=True)

    def save(self) -> None:
        try:
            self._path.write_text(
                json.dumps(self._data, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except Exception:
            logger.debug("Failed to save runtime profile", exc_info=True)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value


def collect_startup_diagnostics(
    *,
    available_cameras: list[int],
    chosen_camera: int | None,
    repository_path: Path,
    has_api_key: bool,
) -> dict[str, str]:
    """Collect lightweight startup diagnostics for logging and doctor output."""
    diagnostics = {
        "api_key": "present" if has_api_key else "missing",
        "db": "ok" if repository_path.exists() else "missing",
        "camera.available": ",".join(map(str, available_cameras)) if available_cameras else "none",
        "camera.selected": str(chosen_camera) if chosen_camera is not None else "none",
        "yolo.weights": "ok" if Path(config.YOLO_MODEL).exists() else "missing",
        "runtime.provider": _detect_runtime_provider(),
        "audio.input": _has_import("pyaudio"),
        "audio.output": _has_import("sounddevice"),
    }
    return diagnostics


def _has_import(module_name: str) -> str:
    try:
        __import__(module_name)
        return "ok"
    except Exception:
        return "missing"


def _detect_runtime_provider() -> str:
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if any("CUDA" in provider for provider in providers):
            return "cuda"
        if any("Dml" in provider or "DML" in provider for provider in providers):
            return "directml"
        return "cpu"
    except Exception:
        return "unknown"
