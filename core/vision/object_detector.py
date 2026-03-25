"""YOLOv8 local object detection.

Wraps the Ultralytics YOLOv8 nano model to produce ObjectDetection objects
compatible with the rest of the FaceVoice pipeline.  The model is loaded
lazily on first use and is thread-safe via double-checked locking.
"""

import logging
import threading
from typing import Optional

import numpy as np

from config import YOLO_MODEL, YOLO_CONFIDENCE
from core.errors import VisionError
from core.types import BBox, ObjectDetection

logger = logging.getLogger(__name__)

from config import OBJECT_EXCLUDED_CLASSES
_EXCLUDED_CLASS_IDS: frozenset[int] = frozenset(OBJECT_EXCLUDED_CLASSES)


class ObjectDetector:
    """Detects objects in frames using YOLOv8 nano model (local, free).

    Lazy-loads the model on first use.  Thread-safe via double-checked locking.
    Auto-downloads ``yolov8n.pt`` (~6 MB) on the very first run.
    """

    def __init__(
        self,
        model_path: str = YOLO_MODEL,
        confidence: float = YOLO_CONFIDENCE,
    ) -> None:
        self._model_path = model_path
        self._confidence = confidence
        self._model: Optional[object] = None  # ultralytics.YOLO
        self._init_lock = threading.Lock()
        self._init_failed = False

    # ── public API ────────────────────────────────────────────────

    @property
    def model(self):
        """Return the underlying YOLO instance, initialising if needed."""
        if self._init_failed:
            return None
        if self._model is None:
            with self._init_lock:
                if self._model is None and not self._init_failed:
                    self._init_model()
        return self._model

    def detect(self, frame: np.ndarray) -> list[ObjectDetection]:
        """Run YOLO on a BGR frame, return ObjectDetection list.

        Args:
            frame: HxWx3 uint8 BGR image (OpenCV convention).

        Returns:
            A list of :class:`ObjectDetection` sorted by descending
            confidence.  The ``person`` class (id 0) is excluded because
            the face detector already handles people.
        """
        if frame is None or frame.size == 0:
            return []

        model = self.model
        if model is None:
            return []

        try:
            results = model(frame, conf=self._confidence, verbose=False)
        except (RuntimeError, MemoryError) as exc:
            raise VisionError(f"YOLO detection failed: {exc}") from exc
        except Exception as exc:
            logger.warning("Non-critical YOLO error: %s", exc)
            return []

        detections: list[ObjectDetection] = []
        if not results or len(results) == 0:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id in _EXCLUDED_CLASS_IDS:
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # Filter out tiny detections (likely noise).
            if (x2 - x1) * (y2 - y1) < 400:
                continue

            label = model.names.get(cls_id, f"class_{cls_id}")

            detections.append(
                ObjectDetection(
                    label=label,
                    confidence=conf,
                    bbox=BBox(x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)),
                    class_id=cls_id,
                )
            )

        # Best detections first.
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def close(self) -> None:
        """Release the underlying YOLO model."""
        self._model = None

    # ── internal ──────────────────────────────────────────────────

    def _init_model(self) -> None:
        """Initialise Ultralytics YOLO (downloads weights on first run)."""
        try:
            from ultralytics import YOLO

            logger.info(
                "Initialising YOLO model '%s' (confidence=%.2f)",
                self._model_path,
                self._confidence,
            )
            model = YOLO(self._model_path)
            self._model = model
            logger.info("YOLO model ready (%d classes)", len(model.names))
        except Exception:
            self._init_failed = True
            logger.exception(
                "Failed to initialise YOLO model '%s'", self._model_path
            )
