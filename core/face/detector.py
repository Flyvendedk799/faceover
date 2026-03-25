"""Face detection using InsightFace's FaceAnalysis.

Wraps the InsightFace buffalo_l model to produce Detection objects
compatible with the rest of the FaceVoice pipeline.
"""

import logging
import threading
from typing import Optional

import numpy as np

from core.types import BBox, Detection
from core.errors import DetectionError
from config import FACE_DETECT_THRESHOLD

logger = logging.getLogger(__name__)


class FaceDetector:
    """Detects faces in BGR frames using InsightFace.

    The underlying FaceAnalysis model is initialised lazily on the first
    call to ``detect`` so that import-time side effects are avoided and
    model download happens in a controlled context.
    """

    def __init__(
        self,
        det_threshold: float = FACE_DETECT_THRESHOLD,
        model_name: str = "buffalo_l",
        ctx_id: int = 0,
        det_size: tuple[int, int] = (384, 384),
    ) -> None:
        self._det_threshold = det_threshold
        self._model_name = model_name
        self._ctx_id = ctx_id
        self._det_size = det_size
        self._app: Optional[object] = None  # insightface.app.FaceAnalysis
        self._init_lock = threading.Lock()
        self._init_failed = False

    # ── public API ────────────────────────────────────────────────

    @property
    def app(self):
        """Return the underlying FaceAnalysis instance, initialising if needed."""
        if self._init_failed:
            return None
        if self._app is None:
            with self._init_lock:
                if self._app is None and not self._init_failed:
                    self._init_model()
        return self._app

    def close(self) -> None:
        """Release the underlying ONNX sessions."""
        self._app = None

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run face detection on a BGR numpy frame.

        Args:
            frame: HxWx3 uint8 BGR image (OpenCV convention).

        Returns:
            A list of ``Detection`` objects sorted by descending confidence.
            Each detection contains a bounding box, confidence score, and
            the 5-point facial landmarks required for alignment.
        """
        if frame is None or frame.size == 0:
            return []

        app = self.app
        if app is None:
            return []

        try:
            faces = app.get(frame)
        except (RuntimeError, MemoryError) as exc:
            raise DetectionError(f"InsightFace detection failed: {exc}") from exc
        except (ValueError, Exception) as exc:
            logger.warning("Non-critical detection error: %s", exc)
            return []

        detections: list[Detection] = []
        for face in faces:
            score = float(face.det_score)
            if score < self._det_threshold:
                continue

            # InsightFace returns bbox as [x1, y1, x2, y2] float32
            x1, y1, x2, y2 = face.bbox.astype(int)
            bbox = BBox(x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2))

            # 5-point landmarks (eyes, nose, mouth corners) - shape (5, 2)
            landmarks = face.kps.astype(np.float32) if face.kps is not None else None

            # Capture embedding directly from app.get() -- it already runs
            # the recognition model, so reuse the result instead of
            # re-computing in a separate encoder step.
            embedding = None
            if hasattr(face, "normed_embedding") and face.normed_embedding is not None:
                emb = face.normed_embedding.astype(np.float32).flatten()
                norm = np.linalg.norm(emb)
                if norm > 0:
                    embedding = emb / norm

            # Extract age/gender from InsightFace's genderage model.
            age = int(face.age) if hasattr(face, "age") and face.age is not None else 0
            gender_raw = face.gender if hasattr(face, "gender") and face.gender is not None else -1
            gender = "M" if gender_raw == 1 else ("F" if gender_raw == 0 else "")

            detections.append(
                Detection(bbox=bbox, confidence=score, landmarks=landmarks,
                          embedding=embedding, age=age, gender=gender)
            )

        # Sort by confidence descending so the best detection is first.
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    # ── internal ──────────────────────────────────────────────────

    def _init_model(self) -> None:
        """Initialise InsightFace FaceAnalysis (downloads model on first run)."""
        try:
            from insightface.app import FaceAnalysis

            logger.info(
                "Initialising InsightFace model '%s' (det_size=%s, ctx=%d)",
                self._model_name,
                self._det_size,
                self._ctx_id,
            )
            app = FaceAnalysis(name=self._model_name, providers=self._providers())
            app.prepare(ctx_id=self._ctx_id, det_size=self._det_size)
            self._app = app
            logger.info("InsightFace model ready")
        except Exception:
            self._init_failed = True
            logger.exception(
                "Failed to initialise InsightFace model '%s'", self._model_name
            )

    @staticmethod
    def _providers() -> list[str]:
        """Choose ONNX Runtime execution providers (prefer GPU if available)."""
        try:
            import onnxruntime as ort

            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except ImportError:
            pass
        return ["CPUExecutionProvider"]
