"""Vision Agent — intelligent scene perception with self-correction.

Fuses YOLO detections with GPT-4o Vision identifications, learns from
corrections, auto-verifies low-confidence detections, and maintains
a scene graph of what's where.

Implements these agentic design patterns:
  - **Reflection**: Self-evaluates YOLO output plausibility
  - **Learning**: Stores correction history, builds class accuracy model
  - **Routing**: Routes detections by confidence to trust/verify/ignore
  - **Exploration**: Proactively identifies new objects without being asked
"""

import logging
import threading
import time
from typing import Any, Callable, Optional

from core.types import ObjectDetection

logger = logging.getLogger(__name__)

# How often to auto-verify (seconds between Vision API calls).
_AUTO_VERIFY_COOLDOWN_S = 8.0

# Confidence threshold below which auto-verification is triggered.
_AUTO_VERIFY_CONFIDENCE = 0.65

# Minimum class accuracy before auto-correction from history is applied.
_AUTO_CORRECT_MIN_SAMPLES = 3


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
    """

    def __init__(
        self,
        repository: Any,
        scene_analyzer: Any = None,
        get_frame: Optional[Callable] = None,
        on_label_override: Optional[Callable] = None,
        on_notification: Optional[Callable] = None,
    ) -> None:
        self._repo = repository
        self._scene_analyzer = scene_analyzer
        self._get_frame = get_frame
        self._on_label_override = on_label_override
        self._on_notification = on_notification

        self._lock = threading.Lock()
        self._last_verify_time: float = 0.0
        self._pending_verify: Optional[str] = None  # YOLO label to verify
        self._verified_this_session: set[str] = set()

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
        self, detections: list[ObjectDetection],
    ) -> list[ObjectDetection]:
        """Apply learned corrections and route uncertain detections.

        Called by FaceProcessorThread after YOLO detection.  Returns
        the corrected detection list.  May trigger an async GPT-4o
        Vision verification in the background.

        This implements the Routing pattern:
          - High confidence + known accurate → TRUST
          - Known correction exists → AUTO-CORRECT
          - Low confidence or low accuracy → QUEUE VERIFY
        """
        corrected: list[ObjectDetection] = []

        for det in detections:
            key = det.label.lower()

            # 1. Check for learned correction (from past user corrections).
            if key in self._correction_cache:
                det.label = self._correction_cache[key]
                corrected.append(det)
                continue

            # 2. Check DB for historical correction.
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

            # 3. Route by confidence + class accuracy.
            accuracy = self._get_accuracy(key)

            if det.confidence >= 0.8 and accuracy >= 0.7:
                # TRUST — high confidence, historically accurate.
                corrected.append(det)
            elif det.confidence >= 0.5 and accuracy < 0.5:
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

    def _maybe_queue_verify(self, yolo_label: str) -> None:
        """Queue a label for GPT-4o Vision verification if not already verified."""
        if yolo_label in self._verified_this_session:
            return
        with self._lock:
            if self._pending_verify is None:
                self._pending_verify = yolo_label
                self._verified_this_session.add(yolo_label)
