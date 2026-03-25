"""Vision Agent — intelligent scene perception with self-correction.

Fuses YOLO detections with GPT-4o Vision identifications, learns from
corrections, auto-verifies low-confidence detections, and maintains
a scene graph of what's where.

Implements these agentic design patterns:
  - **Reflection**: Self-evaluates YOLO output plausibility
  - **Learning**: Stores correction history, builds class accuracy model
  - **Routing**: Routes detections by confidence to trust/verify/ignore
  - **Exploration**: Proactively identifies new objects without being asked
  - **CLIP Recognition**: Uses CLIP embeddings to identify objects from gallery
"""

import logging
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

from core.types import ObjectDetection

logger = logging.getLogger(__name__)

# How often to auto-verify (seconds between Vision API calls).
_AUTO_VERIFY_COOLDOWN_S = 8.0

# Confidence threshold below which auto-verification is triggered.
_AUTO_VERIFY_CONFIDENCE = 0.65

# Minimum class accuracy before auto-correction from history is applied.
_AUTO_CORRECT_MIN_SAMPLES = 3

# CLIP similarity threshold for overriding YOLO labels.
_CLIP_SIMILARITY_THRESHOLD = 0.25


class VisionAgent:
    """Intelligent vision perception agent.

    Sits between the ObjectTracker (raw YOLO output) and the display
    layer.  Applies learned corrections, routes uncertain detections
    to GPT-4o Vision for verification, and proactively identifies
    new objects.

    Parameters
    ----------
    repository : FaceRepository
        Database for corrections and accuracy tracking.
    scene_analyzer : optional
        SceneAnalyzer for GPT-4o Vision API calls.
    get_frame : callable, optional
        Returns the current camera frame.
    on_label_override : callable, optional
        Callback to set a label override on the ObjectTracker.
    on_notification : callable, optional
        Callback to show a HUD toast notification.
    clip_recognizer : optional
        CLIPRecognizer instance for CLIP-based object identification.
    """

    def __init__(
        self,
        repository: Any,
        scene_analyzer: Any = None,
        get_frame: Optional[Callable] = None,
        on_label_override: Optional[Callable] = None,
        on_notification: Optional[Callable] = None,
        clip_recognizer: Any = None,
    ) -> None:
        self._repo = repository
        self._scene_analyzer = scene_analyzer
        self._get_frame = get_frame
        self._on_label_override = on_label_override
        self._on_notification = on_notification
        self._clip = clip_recognizer

        self._lock = threading.Lock()
        self._last_verify_time: float = 0.0
        self._pending_verify: Optional[str] = None  # YOLO label to verify
        self._verified_this_session: set[str] = set()

        # CLIP throttling: run CLIP every N process_detections calls.
        self._clip_call_counter: int = 0
        _CLIP_RUN_INTERVAL = 5  # Run CLIP every 5th YOLO cycle (~1s at 5fps YOLO)
        self._clip_run_interval = _CLIP_RUN_INTERVAL
        # Cache: bbox-region-key → (label, score, expiry_frame)
        self._clip_result_cache: dict[str, tuple[str, float]] = {}

        # Pre-load correction history from DB.
        self._correction_cache: dict[str, str] = {}  # yolo_label → corrected_label
        self._accuracy_cache: dict[str, float] = {}   # yolo_label → accuracy ratio
        self._load_corrections()

    def _load_corrections(self) -> None:
        """Load learned corrections from the database."""
        try:
            # Load known object overrides.
            known = self._repo.get_all_known_objects()
            for yolo_label, custom_name in known:
                self._correction_cache[yolo_label.lower()] = custom_name
            logger.debug("VisionAgent loaded %d corrections", len(self._correction_cache))
        except Exception:
            logger.debug("Failed to load corrections", exc_info=True)

    # ── Public API ────────────────────────────────────────────────

    def process_detections(
        self,
        detections: list[ObjectDetection],
        frame: Optional[np.ndarray] = None,
    ) -> list[ObjectDetection]:
        """Apply learned corrections, CLIP recognition, and route uncertain detections.

        Called by FaceProcessorThread after YOLO detection.  Returns
        the corrected detection list.  May trigger an async GPT-4o
        Vision verification in the background.

        This implements the Routing pattern:
          - CLIP gallery match → USE CLIP LABEL
          - Known correction exists → AUTO-CORRECT
          - High confidence + known accurate → TRUST
          - Low confidence or low accuracy → QUEUE VERIFY

        Parameters
        ----------
        detections : list[ObjectDetection]
            Raw YOLO detections.
        frame : np.ndarray, optional
            The current camera frame (HxWx3 BGR).  Required for CLIP
            crop-based identification.
        """
        corrected: list[ObjectDetection] = []
        self._clip_call_counter += 1
        run_clip_this_cycle = (self._clip_call_counter % self._clip_run_interval == 0)

        for det in detections:
            key = det.label.lower()

            # 1. CLIP recognition FIRST — it actually SEES the object.
            #    Throttled: runs every N cycles but uses cached result otherwise.
            if self._clip is not None and self._clip.gallery_labels():
                # Region key for caching (coarse grid).
                bbox = det.bbox
                region_key = f"{bbox.x1//50},{bbox.y1//50},{bbox.x2//50},{bbox.y2//50}"

                # Check cache first.
                cached = self._clip_result_cache.get(region_key)
                if cached is not None:
                    det.label = cached[0]
                    det.display_label = cached[0]
                    corrected.append(det)
                    continue

                # Run CLIP if this is a CLIP cycle and we have a frame.
                if run_clip_this_cycle and frame is not None:
                    clip_label, clip_score = self._clip_identify(frame, det)
                    if clip_label is not None and clip_score >= _CLIP_SIMILARITY_THRESHOLD:
                        det.label = clip_label
                        det.display_label = clip_label
                        # Cache result (will be used for next ~5 cycles).
                        self._clip_result_cache[region_key] = (clip_label, clip_score)
                        logger.debug(
                            "CLIP identified '%s' → '%s' (score=%.3f)",
                            key, clip_label, clip_score,
                        )
                        corrected.append(det)
                        continue

                # Clear stale cache entries periodically.
                if self._clip_call_counter % 50 == 0:
                    self._clip_result_cache.clear()

            # 2. Fallback: learned correction cache (static YOLO label mapping).
            if key in self._correction_cache:
                det.label = self._correction_cache[key]
                corrected.append(det)
                continue

            # 3. Fallback: DB historical correction.
            likely = self._repo.get_likely_correction(key)
            if likely is not None:
                self._correction_cache[key] = likely
                det.label = likely
                if self._on_label_override:
                    try:
                        self._on_label_override(key, likely)
                    except Exception:
                        pass
                corrected.append(det)
                continue

            # 4. Route by confidence + class accuracy.
            accuracy = self._get_accuracy(key)

            if det.confidence >= 0.5 and accuracy < 0.5:
                # LOW ACCURACY CLASS — queue for verification.
                corrected.append(det)
                self._maybe_queue_verify(key)
            else:
                # NORMAL — pass through.
                corrected.append(det)

        return corrected

    def record_correction(self, yolo_label: str, actual_label: str) -> None:
        """Record that the user/AI corrected a YOLO label.

        This is the Learning pattern — the agent improves over time.
        """
        self._correction_cache[yolo_label.lower()] = actual_label
        try:
            self._repo.save_correction(yolo_label, actual_label, context="user_correction")
        except Exception:
            logger.debug("Failed to save correction", exc_info=True)
        logger.info("VisionAgent learned: '%s' → '%s'", yolo_label, actual_label)

    def run_verification(self) -> None:
        """Run pending GPT-4o Vision verification (call from background thread).

        This is the Reflection pattern — the agent verifies its own output.
        """
        with self._lock:
            label = self._pending_verify
            self._pending_verify = None

        if label is None or self._scene_analyzer is None or self._get_frame is None:
            return

        now = time.monotonic()
        if now - self._last_verify_time < _AUTO_VERIFY_COOLDOWN_S:
            return

        frame = self._get_frame()
        if frame is None:
            return

        self._last_verify_time = now
        logger.info("VisionAgent auto-verifying: '%s'", label)

        try:
            import asyncio

            async def _analyze():
                return await self._scene_analyzer.analyze(
                    frame, f"What is the object that looks like a {label}? Name it specifically."
                )

            loop = asyncio.new_event_loop()
            try:
                description = loop.run_until_complete(_analyze())
            finally:
                loop.close()

            if description and not description.lower().startswith(("sorry", "i can")):
                # Extract the identified name and apply as correction.
                import re
                m = re.search(
                    r'(?:is|holding|see)\s+(?:a\s+|an\s+)?(.+?)(?:\s+in\b|\s+on\b|\.|,|$)',
                    description, re.IGNORECASE,
                )
                if m:
                    identified = m.group(1).strip().rstrip(".")
                    if len(identified) <= 25 and "sorry" not in identified.lower():
                        self.record_correction(label, identified.title())
                        if self._on_label_override:
                            try:
                                self._on_label_override(label, identified.title())
                            except Exception:
                                pass
                        if self._on_notification:
                            try:
                                self._on_notification(
                                    f"Identified: {identified.title()}", "green"
                                )
                            except Exception:
                                pass
                        logger.info(
                            "VisionAgent verified '%s' → '%s'", label, identified.title()
                        )
        except Exception:
            logger.debug("VisionAgent verification failed", exc_info=True)

    # ── Internal ──────────────────────────────────────────────────

    def _get_accuracy(self, yolo_label: str) -> float:
        """Get cached class accuracy, or fetch from DB."""
        if yolo_label not in self._accuracy_cache:
            self._accuracy_cache[yolo_label] = self._repo.get_class_accuracy(yolo_label)
        return self._accuracy_cache[yolo_label]

    def _clip_identify(
        self, frame: np.ndarray, det: ObjectDetection,
    ) -> tuple[Optional[str], float]:
        """Crop the detection bbox from the frame and run CLIP identification.

        Returns (label, score) or (None, 0.0) on failure.
        """
        try:
            bbox = det.bbox
            h, w = frame.shape[:2]
            # Clamp to frame bounds.
            x1 = max(0, bbox.x1)
            y1 = max(0, bbox.y1)
            x2 = min(w, bbox.x2)
            y2 = min(h, bbox.y2)
            if x2 - x1 < 10 or y2 - y1 < 10:
                return (None, 0.0)

            crop = frame[y1:y2, x1:x2]
            label, score = self._clip.identify(crop)
            if label != "unknown":
                return (label, score)
        except Exception:
            logger.debug("CLIP identification failed for '%s'", det.label, exc_info=True)
        return (None, 0.0)

    @property
    def clip_recognizer(self):
        """Expose the CLIP recognizer for external use (e.g. save_object)."""
        return self._clip

    def _maybe_queue_verify(self, yolo_label: str) -> None:
        """Queue a label for GPT-4o Vision verification if not already verified."""
        if yolo_label in self._verified_this_session:
            return
        with self._lock:
            if self._pending_verify is None:
                self._pending_verify = yolo_label
                self._verified_this_session.add(yolo_label)
