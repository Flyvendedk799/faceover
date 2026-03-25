"""Camera capture thread for desktop platform.

Reads frames from an OpenCV VideoCapture device on a dedicated QThread
and emits them as PyQt signals for downstream processing and display.
"""

import logging
import os
import time
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from config import CAMERA_FPS, CAMERA_HEIGHT, CAMERA_INDEX, CAMERA_WIDTH

logger = logging.getLogger(__name__)


class CameraThread(QThread):
    """Captures frames from a webcam on a background thread.

    Signals:
        frame_ready: Emitted with each captured BGR numpy frame.
        error_occurred: Emitted with an error message string on failure.

    Usage::

        camera = CameraThread()
        camera.frame_ready.connect(on_frame)
        camera.start()
        ...
        camera.stop()
        camera.wait()
    """

    frame_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        target_fps: int = CAMERA_FPS,
        parent: Optional[QThread] = None,
    ) -> None:
        super().__init__(parent)
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._target_fps = max(1, target_fps)
        self._frame_interval = 1.0 / self._target_fps

        self._running = False
        self._cap: Optional[cv2.VideoCapture] = None
        self._pending_switch: Optional[int] = None
        self._measured_fps: float = 0.0

    # ── public API ────────────────────────────────────────────────

    @staticmethod
    def enumerate_cameras(max_check: int = 5) -> list[int]:
        """Return a list of available camera indices that can read frames."""
        available = []
        for i in range(max_check):
            try:
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        available.append(i)
                    cap.release()
            except Exception:
                pass
        return available

    def switch_camera(self, index: int) -> None:
        """Switch to a different camera index.

        Non-blocking: sets a pending switch that the capture loop picks
        up on its next iteration.  Never blocks the GUI thread.
        """
        self._pending_switch = index
        logger.info("Camera switch requested to index %d", index)

    @property
    def camera_index(self) -> int:
        return self._camera_index

    @property
    def measured_fps(self) -> float:
        return self._measured_fps or float(self._target_fps)

    def stop(self) -> None:
        """Signal the capture loop to stop.

        Call ``wait()`` afterwards to block until the thread finishes.
        """
        self._running = False

    @property
    def is_running(self) -> bool:
        """Whether the capture loop is currently active."""
        return self._running

    # ── QThread override ─────────────────────────────────────────

    def run(self) -> None:
        """Main capture loop with auto-retry on failure."""
        self._running = True
        retry_delay = 1.0
        max_retry_delay = 15.0

        while self._running:
            if not self._open_camera():
                logger.warning(
                    "Camera open failed — retrying in %.1fs", retry_delay
                )
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, max_retry_delay)
                continue

            # Camera opened successfully — reset retry delay.
            retry_delay = 1.0

            logger.info(
                "Camera capture started  index=%d  resolution=%dx%d  target_fps=%d",
                self._camera_index,
                self._width,
                self._height,
                self._target_fps,
            )

            try:
                self._capture_loop()
            except Exception:
                logger.exception("Unexpected error in camera capture loop")
                self.error_occurred.emit("Camera capture failed — retrying...")
            finally:
                self._release_camera()

            if self._running:
                logger.warning("Camera lost — retrying in %.1fs", retry_delay)
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, max_retry_delay)

        self._running = False
        logger.info("Camera capture stopped")

    # ── internals ─────────────────────────────────────────────────

    def _open_camera(self) -> bool:
        """Open the video capture device. Returns True on success."""
        try:
            backend = cv2.CAP_DSHOW if os.name == "nt" and hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
            self._cap = cv2.VideoCapture(self._camera_index, backend)
            if not self._cap.isOpened():
                msg = f"Failed to open camera at index {self._camera_index}"
                logger.error(msg)
                self.error_occurred.emit(msg)
                return False

            if os.name == "nt" and hasattr(cv2, "VideoWriter_fourcc"):
                self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            self._cap.set(cv2.CAP_PROP_FPS, self._target_fps)

            # Read actual values back (driver may override).
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
            if actual_fps > 0 and actual_fps != self._target_fps:
                logger.warning(
                    "Camera FPS: requested %d but driver reports %.1f — adapting",
                    self._target_fps, actual_fps,
                )
                self._frame_interval = 1.0 / actual_fps
            logger.info(
                "Camera opened  requested=%dx%d@%dfps  actual=%dx%d@%.0ffps  backend=%s",
                self._width, self._height, self._target_fps,
                actual_w, actual_h, actual_fps if actual_fps > 0 else self._target_fps,
                "dshow" if backend == getattr(cv2, "CAP_DSHOW", None) else "default",
            )
            return True

        except Exception:
            logger.exception("Exception opening camera %d", self._camera_index)
            self.error_occurred.emit(
                f"Exception while opening camera {self._camera_index}."
            )
            return False

    def _capture_loop(self) -> None:
        """Read frames in a throttled loop until stopped."""
        assert self._cap is not None

        consecutive_failures = 0
        max_consecutive_failures = 30  # ~1 second at 30fps
        fps_window_start = time.monotonic()
        frames = 0

        while self._running:
            # Check for pending camera switch (non-blocking hot-swap).
            if self._pending_switch is not None:
                new_idx = self._pending_switch
                self._pending_switch = None
                logger.info("Switching camera %d → %d", self._camera_index, new_idx)
                self._release_camera()
                self._camera_index = new_idx
                if not self._open_camera():
                    logger.error("Failed to open camera %d", new_idx)
                    break
                consecutive_failures = 0

            ret, frame = self._cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    msg = "Camera read failed too many times in a row"
                    logger.error(msg)
                    self.error_occurred.emit(msg)
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            self.frame_ready.emit(frame)
            frames += 1
            now = time.monotonic()
            if now - fps_window_start >= 1.0:
                self._measured_fps = frames / (now - fps_window_start)
                frames = 0
                fps_window_start = now

            # Note: cap.read() already blocks until the next frame is
            # ready from the camera driver, so no explicit sleep is needed.
            # The actual FPS is determined by the camera hardware.

    def _release_camera(self) -> None:
        """Safely release the capture device."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                logger.exception("Error releasing camera")
            finally:
                self._cap = None
