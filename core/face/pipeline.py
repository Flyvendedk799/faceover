"""Face recognition pipeline: detect -> encode -> match -> track.

Orchestrates the full per-frame face processing loop.  Designed to be
called from a dedicated face-processing thread -- all internal state
is guarded by a lock so concurrent reads from the GUI thread are safe.
"""

import logging
import threading
from typing import Optional

import numpy as np

from config import AUTO_LEARN_QUALITY_GATE, FACE_DETECT_INTERVAL, MAX_EMBEDDINGS_PER_PERSON
from core.types import TrackedFace
from core.errors import DetectionError, EncodingError

from core.face.detector import FaceDetector
from core.face.encoder import FaceEncoder
from core.face.matcher import FaceMatcher
from core.face.tracker import FaceTracker

logger = logging.getLogger(__name__)


class FacePipeline:
    """End-to-end face recognition pipeline.

    Typical usage::

        pipeline = FacePipeline()
        pipeline.matcher.load_from_db(repository)

        while running:
            frame = camera.read()
            faces = pipeline.process_frame(frame)
            # `faces` is a list of TrackedFace with identity info filled in
    """

    def __init__(
        self,
        detect_interval: int = FACE_DETECT_INTERVAL,
        detector: Optional[FaceDetector] = None,
        encoder: Optional[FaceEncoder] = None,
        matcher: Optional[FaceMatcher] = None,
        tracker: Optional[FaceTracker] = None,
    ) -> None:
        self._detect_interval = max(1, detect_interval)
        self._frame_count = 0
        self._lock = threading.Lock()

        # Sub-components (create defaults if not injected).
        self.detector = detector or FaceDetector()
        self.matcher = matcher or FaceMatcher()
        self.tracker = tracker or FaceTracker()

        # Encoder shares the detector's InsightFace app so the model
        # is loaded only once.
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = FaceEncoder()

        self._app_shared = False

        # Performance tracking for adaptive tuning.
        self._detect_times: list[float] = []
        self._tune_counter = 0

        # Optional repository for persisting learned embeddings.
        self._repo = None
        # Track how many embeddings we've added per person this session
        # to avoid exceeding MAX_EMBEDDINGS_PER_PERSON.
        self._session_embedding_counts: dict[int, int] = {}

    def set_repository(self, repository) -> None:
        """Attach a database repository for auto-learning embeddings."""
        self._repo = repository

    # ── public API ────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> list[TrackedFace]:
        """Run the pipeline for a single BGR video frame.

        On detection frames (every *detect_interval* frames) the full
        detect -> encode -> match -> track cycle runs.  On intermediate
        frames only the tracker is updated (near-zero cost).

        Args:
            frame: HxWx3 uint8 BGR image.

        Returns:
            All currently active ``TrackedFace`` objects with the latest
            bounding boxes and (where available) identity information.
        """
        with self._lock:
            self._frame_count += 1
            is_detect_frame = (self._frame_count % self._detect_interval) == 1

        if is_detect_frame:
            return self._run_detection(frame)
        else:
            return self._run_tracking_only()

    def close(self) -> None:
        """Release model resources held by the detector and encoder."""
        self.detector.close()
        self.encoder.close()

    def reset(self) -> None:
        """Clear tracker state (e.g. on camera switch)."""
        with self._lock:
            self._frame_count = 0
        self.tracker.reset()

    # ── internals ─────────────────────────────────────────────────

    def _ensure_shared_app(self) -> None:
        """Lazily share the detector's FaceAnalysis app with the encoder.

        Called once after the detector has initialised its model so that
        both detection and recognition use the same ONNX session.
        """
        if self._app_shared:
            return
        try:
            app = self.detector.app
            if app is None:
                return  # Detector init failed; encoder will try its own
            self.encoder.set_app(app)
            # Prevent encoder from creating its own FaceAnalysis instance.
            self.encoder._init_failed = True
            self._app_shared = True
            logger.debug("Shared InsightFace app between detector and encoder")
        except Exception:
            logger.warning(
                "Could not share InsightFace app; encoder will use its own"
            )

    def _run_detection(self, frame: np.ndarray) -> list[TrackedFace]:
        """Full detection frame: detect -> track -> encode new -> match."""
        self._ensure_shared_app()

        # 1. Detect faces in the frame (with timing for adaptive tuning).
        import time as _time
        t0 = _time.perf_counter()
        try:
            detections = self.detector.detect(frame)
        except DetectionError:
            logger.warning("Detection error -- skipping frame", exc_info=True)
            return self._run_tracking_only()

        detect_ms = (_time.perf_counter() - t0) * 1000
        self._detect_times.append(detect_ms)
        if len(self._detect_times) > 30:
            self._detect_times = self._detect_times[-30:]

        # Adaptive tuning: adjust detect interval based on actual performance.
        self._tune_counter += 1
        if self._tune_counter % 60 == 0 and self._detect_times:
            avg_ms = sum(self._detect_times) / len(self._detect_times)
            old_interval = self._detect_interval
            if avg_ms > 150 and self._detect_interval < 10:
                self._detect_interval += 1
            elif avg_ms < 50 and self._detect_interval > 3:
                self._detect_interval -= 1
            if self._detect_interval != old_interval:
                logger.info(
                    "Adaptive tuning: detect_interval %d -> %d (avg %.1fms)",
                    old_interval, self._detect_interval, avg_ms,
                )
            else:
                logger.debug("Avg face detection: %.1fms (interval=%d)", avg_ms, self._detect_interval)

        # 2. Update the tracker with new detections.
        active, new_faces, lost_faces = self.tracker.update(detections)

        if detections:
            logger.debug(
                "Detection: %d faces detected, %d active tracks, %d new, %d lost",
                len(detections), len(active), len(new_faces), len(lost_faces),
            )

        # 3. For NEW tracks, extract embeddings and attempt matching.
        for face in new_faces:
            try:
                self._identify_face(frame, face, detections)
            except EncodingError:
                logger.warning(
                    "Encoding error for track %s -- skipping", face.track_id,
                    exc_info=True,
                )

        # 4. For ANY track still without an embedding, try to grab one
        #    from the detection results directly.  This catches the case
        #    where the separate encoder step fails but app.get() already
        #    computed an embedding during detection.
        #    IMMEDIATELY match against gallery so re-appearing faces are
        #    identified on the first frame (not after 10 detection frames).
        for face in active:
            if face.embedding is None:
                det = self._find_detection_for_face(face, detections)
                if det is not None and det.embedding is not None:
                    face.embedding = det.embedding
                    logger.info(
                        "Track %s got embedding from detector (fallback)",
                        face.track_id,
                    )
                    # Immediately try to identify this new embedding.
                    if not face.is_known:
                        match = self.matcher.find_match(face.embedding)
                        if match is not None:
                            logger.info(
                                "Track %s matched '%s' (score=%.3f, person_id=%d)",
                                face.track_id, match.person_name, match.score, match.person_id,
                            )
                            face.person_id = match.person_id
                            face.person_name = match.person_name
                            face.match_score = match.score
                            face.is_new = False
                            self._auto_learn_embedding(
                                match.person_id, match.person_name,
                                face.embedding, quality=face.confidence,
                            )
                            logger.info(
                                "Track %s immediately identified as '%s' "
                                "(score=%.3f)",
                                face.track_id, match.person_name,
                                match.score,
                            )

        # 4b. Update age/gender/engagement from detection attributes.
        for face in active:
            det = self._find_detection_for_face(face, detections)
            if det is not None:
                if det.age > 0:
                    face.age = det.age
                if det.gender:
                    face.gender = det.gender
                # Compute engagement: face size (larger = closer = more engaged)
                # + how centered the face is (center of frame = more engaged).
                face_area = face.bbox.width * face.bbox.height
                frame_area = 640 * 480  # approximate
                size_score = min(1.0, face_area / (frame_area * 0.15))
                cx, _ = face.bbox.center
                center_score = 1.0 - abs(cx - 320) / 320.0
                face.engagement = 0.6 * size_score + 0.4 * center_score

        # 5. For tracks that have been active but are still unknown,
        #    re-attempt matching periodically (every ~5 detection frames).
        for face in active:
            if not face.is_known and not face.is_new and face.embedding is not None:
                if face.frame_count % 5 == 0:
                    match = self.matcher.find_match(face.embedding)
                    if match is not None:
                        face.person_id = match.person_id
                        face.person_name = match.person_name
                        face.match_score = match.score
                        face.is_new = False
                        self._auto_learn_embedding(
                            match.person_id, match.person_name,
                            face.embedding, quality=face.confidence,
                        )
                        logger.info(
                            "Track %s identified as '%s' (score=%.3f)",
                            face.track_id, match.person_name, match.score,
                        )
            elif not face.is_known and not face.is_new and face.embedding is None:
                # Still no embedding -- retry full identification
                if face.frame_count % 5 == 0:
                    try:
                        self._identify_face(frame, face, detections)
                    except EncodingError:
                        pass

        # 6. For known faces, periodically capture diverse embeddings.
        #    Only learn if the new embedding is sufficiently different from
        #    what we already have (cosine similarity < 0.85 = new angle).
        for face in active:
            if face.is_known and face.person_id and face.frame_count % 50 == 0:
                det = self._find_detection_for_face(face, detections)
                if det is not None and det.embedding is not None:
                    # Check diversity: only learn if embedding is novel.
                    existing_match = self.matcher.find_match(det.embedding)
                    if existing_match is None or existing_match.score < 0.85:
                        self._auto_learn_embedding(
                            face.person_id, face.person_name or "",
                            det.embedding, quality=face.confidence,
                        )

        # 7. Record co-occurrences between known faces.
        self._record_co_occurrences(active)

        return active

    def _record_co_occurrences(self, faces: list[TrackedFace]) -> None:
        """Record when 2+ known people are visible simultaneously."""
        if self._repo is None:
            return
        known = [f for f in faces if f.is_known and f.person_id is not None]
        if len(known) < 2:
            return
        # Record every ~30 detection frames (~5 seconds).
        if self._frame_count % 30 != 0:
            return
        for i, a in enumerate(known):
            for b in known[i + 1:]:
                try:
                    self._repo.record_co_occurrence(a.person_id, b.person_id)
                except Exception:
                    pass

    def _run_tracking_only(self) -> list[TrackedFace]:
        """Non-detection frame: just advance the tracker."""
        active, _, _ = self.tracker.update(None)
        return active

    def _identify_face(
        self,
        frame: np.ndarray,
        face: TrackedFace,
        detections: list,
    ) -> None:
        """Encode and match a single tracked face.

        Finds the detection whose bbox matches the track, extracts the
        embedding, and looks up the identity in the matcher gallery.
        """
        # Find the corresponding detection (by bbox equality).
        det = self._find_detection_for_face(face, detections)
        if det is None:
            return

        embedding = self.encoder.encode(frame, det)
        if embedding is None:
            return

        face.embedding = embedding

        match = self.matcher.find_match(embedding)
        if match is not None:
            face.person_id = match.person_id
            face.person_name = match.person_name
            face.match_score = match.score
            face.is_new = False
            self._auto_learn_embedding(
                match.person_id, match.person_name, embedding,
                quality=face.confidence,
            )
            logger.info(
                "Track %s identified as '%s' (score=%.3f)",
                face.track_id,
                match.person_name,
                match.score,
            )

    def _auto_learn_embedding(
        self, person_id: int, name: str, embedding: np.ndarray,
        quality: float = 0.5,
    ) -> None:
        """Add a new embedding to the gallery and database for continuous learning.

        Respects MAX_EMBEDDINGS_PER_PERSON across sessions (DB-backed count)
        and a quality gate to skip blurry/partial faces.
        """
        if quality < AUTO_LEARN_QUALITY_GATE:
            return  # Skip low-quality embeddings.

        # Check DB-backed count (cached in session dict to avoid repeated queries).
        count = self._session_embedding_counts.get(person_id, -1)
        if count == -1 and self._repo is not None:
            count = self._repo.get_embedding_count(person_id)
            self._session_embedding_counts[person_id] = count
        elif count == -1:
            count = 0

        if count >= MAX_EMBEDDINGS_PER_PERSON:
            return

        # Add to in-memory matcher with quality score.
        self.matcher.add_embedding(person_id, name, embedding, quality=quality)
        self._session_embedding_counts[person_id] = count + 1

        # Persist to database if available.
        if self._repo is not None:
            try:
                self._repo.add_embedding(
                    person_id, embedding, quality=quality, source="auto_learn",
                )
            except Exception:
                logger.debug("Failed to persist auto-learned embedding", exc_info=True)

        logger.debug(
            "Auto-learned embedding %d/%d for '%s' (id=%d, q=%.2f)",
            count + 1, MAX_EMBEDDINGS_PER_PERSON, name, person_id, quality,
        )

    @staticmethod
    def _find_detection_for_face(face: TrackedFace, detections: list):
        """Return the Detection whose bbox matches *face*, or None."""
        best_det = None
        best_iou = 0.0
        for det in detections:
            iou = face.bbox.iou(det.bbox)
            if iou > best_iou:
                best_iou = iou
                best_det = det
        # Accept if the overlap is very high (same face).
        return best_det if best_iou > 0.5 else None
