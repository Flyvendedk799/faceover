"""Face embedding extraction using InsightFace's ArcFace model.

Produces L2-normalised 512-dimensional embeddings that can be compared
via cosine similarity (equivalent to dot product when normalised).
"""

import logging
import threading
from typing import Optional

import numpy as np

from core.types import Detection
from core.errors import EncodingError

logger = logging.getLogger(__name__)


class FaceEncoder:
    """Extracts 512-dim ArcFace embeddings from detected faces.

    This encoder reuses the same ``FaceAnalysis`` instance that powers
    :class:`~core.face.detector.FaceDetector` so that the recognition
    model is loaded only once.  Pass the detector's ``.app`` property
    to the constructor.

    If no shared app is provided the encoder will create its own
    FaceAnalysis instance on first use (heavier on memory).
    """

    EMBEDDING_DIM = 512

    def __init__(self, insightface_app: Optional[object] = None) -> None:
        self._app = insightface_app  # insightface.app.FaceAnalysis or None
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

    def set_app(self, insightface_app: object) -> None:
        """Attach a shared FaceAnalysis instance (e.g. from the detector)."""
        self._app = insightface_app

    def encode(self, frame: np.ndarray, detection: Detection) -> Optional[np.ndarray]:
        """Extract an L2-normalised 512-dim embedding for a single face.

        Args:
            frame: HxWx3 uint8 BGR image.
            detection: A ``Detection`` whose ``landmarks`` field must be
                populated (required for ArcFace alignment).

        Returns:
            A ``(512,)`` float32 numpy array with unit L2-norm, or
            ``None`` if encoding fails (e.g. missing landmarks).
        """
        if detection.landmarks is None:
            logger.debug("Cannot encode face without landmarks")
            return None

        app = self.app
        if app is None:
            return None

        try:
            # Build a minimal face object that InsightFace's rec model expects.
            face = _make_insightface_face(detection)
            app.models["recognition"].get(frame, face)
            embedding = face.normed_embedding

            if embedding is None:
                logger.debug("Recognition model returned None embedding")
                return None

            embedding = embedding.astype(np.float32).flatten()

            # Ensure L2 normalisation (should already be, but be defensive).
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            return embedding

        except (RuntimeError, MemoryError) as exc:
            raise EncodingError(f"Embedding extraction failed: {exc}") from exc
        except Exception:
            logger.warning("Non-critical encoding error", exc_info=True)
            return None

    def encode_batch(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> list[Optional[np.ndarray]]:
        """Encode multiple detections from the same frame.

        Returns a list parallel to *detections*; entries are ``None``
        where encoding failed.
        """
        return [self.encode(frame, det) for det in detections]

    # ── internal ──────────────────────────────────────────────────

    def _init_model(self) -> None:
        """Fallback: create a standalone FaceAnalysis if none was shared."""
        try:
            from insightface.app import FaceAnalysis

            logger.info("Encoder creating its own FaceAnalysis instance")
            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_size=(640, 640))
            self._app = app
        except Exception:
            self._init_failed = True
            logger.exception("Failed to initialise FaceAnalysis for encoder")


# ── helpers ───────────────────────────────────────────────────────


class _FaceStub:
    """Minimal stand-in for ``insightface.app.common.Face``.

    InsightFace's recognition model only needs ``bbox``, ``kps``
    (landmarks), and writes the result into ``embedding`` /
    ``normed_embedding``.  This avoids importing insightface at
    module level just for the dataclass.
    """

    def __init__(self, bbox: np.ndarray, kps: np.ndarray) -> None:
        self.bbox = bbox
        self.kps = kps
        self.embedding: Optional[np.ndarray] = None
        self.normed_embedding: Optional[np.ndarray] = None


def _make_insightface_face(detection: Detection) -> _FaceStub:
    """Build the minimal face object expected by InsightFace models."""
    bbox = np.array(
        [detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2],
        dtype=np.float32,
    )
    kps = detection.landmarks.astype(np.float32)
    return _FaceStub(bbox=bbox, kps=kps)
